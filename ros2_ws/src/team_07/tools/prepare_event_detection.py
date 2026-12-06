from __future__ import annotations

import csv
import os
import random
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from event_detection_settings import EVENT_CLASSES as CLASSES, EVENT_DATA_FOLDER
from prepare_detection_dataset import xml_box, xml_size
from preprocess_dataset import ROOT, check_classes, letterbox_bgr, read_bgr


LEGACY = ROOT / "datasets/preprocessed/detection"
SUPPLEMENT_MANIFESTS = (
    ROOT / "datasets/public/mission_signs_supplement/manifest.tsv",
    ROOT / "datasets/public/traffic_lights/coco_horizontal/manifest.csv",
    ROOT / "datasets/public/traffic_lights/open_images_vehicle_lights/manifest.csv",
    ROOT / "datasets/public/road_markings/ceymo/manifest.csv",
    ROOT / "datasets/public/road_markings/ceymo/manifest_test.csv",
    ROOT / "datasets/prepared/event_additions/argoverse_hd.csv",
    ROOT / "datasets/public/roadwork_cmu/prepare_event/manifest.csv",
)
OUTPUT = ROOT / EVENT_DATA_FOLDER
VOC = ROOT / "datasets/public/people_vehicles/VOCdevkit/VOC2007"
VOC_TEST_ARCHIVE = VOC.parent.parent / "voc2007_official_test/VOCtest_06-Nov-2007.tar"
VOC_TEST_SOURCE = "https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/index.html"
SPLITS = ("train", "val", "test")
LEGACY_COUNTS = {"train": 8032, "val": 3086, "test": 786}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
TRACON_OVERLAPS = {"tracon__cone (45)", "tracon__cone (90)", "tracon__imh_209_00000000"}
CAR_PERSON_SCOPE = "source_bbox:person,car"
LEGACY_SCOPES = {
    "voc2007": f"{CAR_PERSON_SCOPE}; legacy partial or model-added labels",
    "coco128": "source_bbox:person,car,traffic_light; legacy partial labels",
    "pennfudan": "source_bbox:person; legacy partial or model-added labels",
    "tracon": "source_bbox:traffic_cone; legacy partial or model-added labels",
    "cones_extra": "source_bbox:traffic_cone; legacy partial or model-added labels",
}
SEED = 20261125


@dataclass
class Record:
    stem: str
    source: str
    group: str
    image: Path
    label: Path
    origin: str
    split: str = ""
    previous_split: str = ""
    classes: tuple[int, ...] = ()
    fingerprint: bytes = b""
    reference: str = ""
    annotation_scope: str = ""


def digest(payload: bytes) -> bytes:
    return blake2b(payload, digest_size=16).digest()


def voc_owner(annotation: ET.Element) -> str:
    owner = annotation.findtext("owner/flickrid", "").strip().casefold()
    return digest(owner.encode()).hex() if owner else ""


def read_history() -> tuple[list[Record], set[str], set[str]]:
    records = []
    voc_owners = set()
    voc_ids = set()
    seen = set()
    for split in SPLITS:
        images = sorted(path for path in (LEGACY / "images" / split).iterdir()
                        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file())
        if len(images) != LEGACY_COUNTS[split]:
            raise ValueError(f"기존 {split} 이미지 수가 맞지 않습니다: {len(images):,}장")
        for image in images:
            source, _, source_id = image.stem.partition("__")
            label = LEGACY / "labels" / split / f"{image.stem}.txt"
            payload = image.read_bytes()
            if not label.is_file() or not payload:
                raise ValueError(f"기존 이미지 또는 라벨이 누락됐습니다: {image}")
            fixed = split if split in {"train", "test"} else ""
            group = f"legacy/{image.stem}"
            classes = ()
            scope = LEGACY_SCOPES.get(source, "source_bbox:traffic_light; legacy partial or model-added labels")
            if source == "voc2007":
                annotation = ET.parse(VOC / "Annotations" / f"{source_id}.xml").getroot()
                owner = voc_owner(annotation)
                if not owner:
                    raise ValueError(f"VOC2007 촬영자 정보가 없습니다: {source_id}")
                voc_owners.add(owner)
                voc_ids.add(source_id)
                group = f"voc2007/owner/{owner}"
                classes = tuple(i for i, name in enumerate(CLASSES[:2])
                                if any(obj.findtext("name") == name for obj in annotation.findall("object")))
            elif source.startswith("s2tld_"):
                group = f"legacy/{source}"
            elif image.stem in TRACON_OVERLAPS:
                fixed = "train"
            elif source == "tracon" and split != "train":
                group = f"legacy/tracon/{split}"
            fingerprint = digest(payload)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            records.append(Record(image.stem, source, group, image, label, "legacy", fixed,
                                  split, classes, fingerprint, annotation_scope=scope))
    return records, voc_owners, voc_ids


def read_additions() -> list[Record]:
    records = []
    fields = ("stem", "image", "label", "group", "split_hint", "source")
    for manifest in SUPPLEMENT_MANIFESTS:
        delimiter = "\t" if manifest.suffix == ".tsv" else ","
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream, delimiter=delimiter)
            if not set(fields).issubset(reader.fieldnames or ()):
                raise ValueError(f"증보 자료 목록에 필요한 열이 없습니다: {manifest}")
            for row in reader:
                stem, image, label, group, split, source = ((row[key] or "").strip() for key in fields)
                if (not stem or Path(stem).name != stem or stem in {".", ".."} or not group or not source
                        or split not in SPLITS):
                    raise ValueError(f"증보 자료 목록 {manifest}:{reader.line_num}의 이름 또는 분할이 잘못됐습니다")
                image_path, label_path = Path(image), Path(label)
                if any(path.is_absolute() or ".." in path.parts for path in (image_path, label_path)):
                    raise ValueError(f"증보 자료 목록 {manifest}:{reader.line_num}에 프로젝트 상대 경로를 사용하세요")
                if image_path.suffix.lower() not in IMAGE_SUFFIXES or label_path.suffix != ".txt":
                    raise ValueError(f"증보 자료 목록 {manifest}:{reader.line_num}의 파일 형식이 잘못됐습니다")
                records.append(Record(stem, source, group, ROOT / image_path, ROOT / label_path,
                                      "addition", split, reference=row.get("source_reference", ""),
                                      annotation_scope=row.get("annotation_scope", "")))
    return records


def match_groups(records: list[Record]) -> None:
    groups = defaultdict(list)
    for item in records:
        groups[item.group].append(item)
    for items in groups.values():
        fixed = {item.split for item in items if item.split}
        if len(fixed) > 1:
            examples = [f"{item.split}={item.stem}" for item in items if item.split]
            raise ValueError(f"같은 그룹이나 이미지에 지정한 분할이 서로 다릅니다: {', '.join(examples[:6])}")
        if fixed:
            split = fixed.pop()
            for item in items:
                item.split = split


def prepare_image(item: Record, image: np.ndarray, label: str) -> tuple[bytes, str]:
    check_classes(label, len(CLASSES), item.label)
    processed, geometry = letterbox_bgr(image)
    ok, image_bytes = cv2.imencode(".png", processed, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise ValueError(f"PNG로 저장할 수 없습니다: {item.image}")
    return image_bytes.tobytes(), geometry.transform_labels(label, "detect")


def prepare_addition(item: Record) -> tuple[bytes, str]:
    return prepare_image(item, read_bgr(item.image), item.label.read_text(encoding="utf-8"))


def output_files(item: Record) -> tuple[Path, Path]:
    return (Path("images") / item.split / f"{item.stem}.png",
            Path("labels") / item.split / f"{item.stem}.txt")


def write_processed(item: Record, staging: Path, pixels: bytes, labels: str) -> None:
    image, label = output_files(item)
    (staging / image).write_bytes(pixels)
    (staging / label).write_text(labels, encoding="utf-8")


def official_candidates(archive: tarfile.TarFile, owners: set[str], ids: set[str]):
    base = Path("VOCdevkit/VOC2007")
    test_index = base / "ImageSets/Main/test.txt"
    test_ids = archive.extractfile(test_index.as_posix()).read().decode().split()
    random.Random(SEED).shuffle(test_ids)
    for source_id in test_ids:
        label_path = base / "Annotations" / f"{source_id}.xml"
        annotation = ET.fromstring(archive.extractfile(label_path.as_posix()).read())
        owner = voc_owner(annotation)
        if source_id in ids or not owner or owner in owners:
            continue
        objects = [obj for obj in annotation.findall("object") if obj.findtext("name") in CLASSES[:2]]
        if not objects or any(int(obj.findtext("difficult", "0")) for obj in objects):
            continue
        width, height = xml_size(annotation)
        boxes = [xml_box(obj, CLASSES.index(obj.findtext("name")), width, height) for obj in objects]
        if any(box is None for box in boxes):
            continue
        item = Record(f"voc2007_official_test__{source_id}", "voc2007_official_test",
                      f"voc2007/owner/{owner}", base / "JPEGImages" / f"{source_id}.jpg",
                      label_path, "official_test", previous_split="test",
                      classes=tuple(sorted({box.class_id for box in boxes})),
                      reference=VOC_TEST_SOURCE, annotation_scope=CAR_PERSON_SCOPE)
        label = "\n".join(box.line() for box in boxes) + "\n"
        yield item, label, width, height


def choose_official(records: list[Record], staging: Path, owners: set[str], ids: set[str],
                    targets: dict[str, int]) -> list[Record]:
    fixed = Counter(item.split for item in records)
    need_test = targets["test"] - fixed["test"]
    need_val = targets["val"] + targets["train"] - len(records) + fixed["test"]
    if need_test < 0 or not 0 <= need_val <= targets["val"] - fixed["val"]:
        raise ValueError(f"고정 분할과 80/5/15 목표가 맞지 않습니다: {dict(fixed)} / {targets}")
    if not need_test and not need_val:
        return []

    selected = []
    seen = {item.fingerprint for item in records}
    test_groups = set()
    with tarfile.open(VOC_TEST_ARCHIVE) as archive:
        candidates = list(official_candidates(archive, owners, ids))
        group_sizes = Counter(item.group for item, *_ in candidates)
        for item, label, width, height in candidates:
            if len(selected) < need_test:
                item.split = "test"
            elif item.group not in test_groups and group_sizes[item.group] == 1:
                item.split = "val"
            else:
                continue
            data = archive.extractfile(item.image.as_posix()).read()
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                                 cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            if frame is None or frame.shape[:2] != (height, width):
                continue
            pixels, labels = prepare_image(item, frame, label)
            item.fingerprint = digest(pixels)
            if item.fingerprint in seen:
                continue
            seen.add(item.fingerprint)
            if item.split == "test":
                test_groups.add(item.group)
            write_processed(item, staging, pixels, labels)
            selected.append(item)
            if len(selected) == need_test + need_val:
                break
    if len(selected) != need_test + need_val:
        raise ValueError(f"공식 VOC 시험 적격 사진 {need_test + need_val:,}장이 필요하지만 {len(selected):,}장을 찾았습니다")
    print(f"공식 VOC 시험 사진 추가 val {need_val:,}장, test {need_test:,}장", flush=True)
    return selected


def take_stratified(pool: dict[tuple[int, ...], list[Record]], count: int, split: str) -> None:
    available = sum(len(group) for group in pool.values())
    if not 0 <= count <= available:
        raise ValueError(f"{split} 목표를 맞출 독립 VOC 검증 사진이 부족합니다: {count:,}장 필요, {available:,}장 가능")
    if not count:
        return
    apportioned = {classes: divmod(len(group) * count, available) for classes, group in pool.items()}
    remainder = count - sum(amount for amount, _ in apportioned.values())
    ranked = sorted(pool, key=lambda classes: (apportioned[classes][1], classes), reverse=True)
    largest = set(ranked[:remainder])
    for classes, items in pool.items():
        amount = apportioned[classes][0] + (classes in largest)
        for item in items[:amount]:
            item.split = split
        del items[:amount]


def assign_legacy_validation(records: list[Record], targets: dict[str, int]) -> None:
    shuffled = random.Random(SEED)
    flexible = defaultdict(list)
    for item in records:
        if not item.split:
            flexible[item.group].append(item)

    pool = defaultdict(list)
    march = []
    for items in flexible.values():
        if all(item.source == "s2tld_1080_2020-03-30" for item in items):
            march = items
        elif all(item.source == "tracon" for item in items):
            for item in items:
                item.split = "val"
        elif len(items) == 1 and items[0].source == "voc2007":
            pool[items[0].classes].append(items[0])
        else:
            for item in items:
                item.split = "train"
    for classes in sorted(pool):
        shuffled.shuffle(pool[classes])

    fixed = Counter(item.split for item in records)
    enough_voc = (sum(len(group) for group in pool.values()) + 19) // 20
    remaining_val = targets["val"] - fixed["val"]
    march_split = "val" if remaining_val - len(march) >= enough_voc else "train"
    for item in march:
        item.split = march_split
    if march_split == "val":
        remaining_val -= len(march)
    take_stratified(pool, remaining_val, "val")
    for items in pool.values():
        for item in items:
            item.split = "train"
    actual = Counter(item.split for item in records)
    if actual != targets:
        raise ValueError(f"최종 분할 수 불일치: {dict(actual)} / {targets}")


def write_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def write_dataset(staging: Path, records: list[Record]) -> None:
    stats = defaultdict(Counter)
    source_stats = Counter()
    light_shapes = Counter()
    manifest = []
    groups = defaultdict(set)
    for item in sorted(records, key=lambda entry: (SPLITS.index(entry.split), entry.stem)):
        groups[item.group].add(item.split)
        image, label = output_files(item)
        archive = VOC_TEST_ARCHIVE.relative_to(ROOT) if item.origin == "official_test" else ""
        if item.origin == "official_test":
            source_image, source_label = item.image, item.label
        else:
            source_image, source_label = item.image.relative_to(ROOT), item.label.relative_to(ROOT)
        if item.origin == "legacy":
            (staging / image).symlink_to(os.path.relpath(item.image, start=(OUTPUT / image).parent))
            copyfile(item.label, staging / label)
        boxes = Counter()
        for line in (staging / label).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            class_id, _, _, width, height = line.split()
            boxes[int(class_id)] += 1
            if class_id == "3":
                width, height = float(width), float(height)
                shape = "horizontal" if width >= 1.5 * height else "vertical" if height >= 1.5 * width else "other"
                light_shapes[(item.split, item.source, shape)] += 1
        for scope in ("all", item.split):
            stats[scope]["images"] += 1
            stats[scope]["boxes"] += boxes.total()
            for class_id, count in boxes.items():
                stats[scope][("class_boxes", class_id)] += count
                stats[scope][("class_images", class_id)] += 1
        source_stats[(item.split, item.source, item.origin, item.previous_split, item.annotation_scope)] += 1
        manifest.append((item.stem, item.split, item.source, item.origin, item.previous_split, item.group,
                         image, label, source_image, source_label, item.reference, archive, item.annotation_scope))
    if any(len(splits) > 1 for splits in groups.values()):
        raise ValueError("같은 촬영 그룹이 여러 분할에 배정됐습니다")
    missing = [name for class_id, name in enumerate(CLASSES) if not stats["train"][("class_boxes", class_id)]]
    if missing:
        raise ValueError(f"train에 라벨이 없는 클래스가 있습니다: {', '.join(missing)}")

    write_csv(staging / "manifest.csv",
              ("stem", "split", "source", "origin", "previous_split", "group", "image", "label",
               "source_image", "source_label", "source_reference", "archive", "annotation_scope"), manifest)
    write_csv(staging / "source_stats.csv",
              ("split", "source", "origin", "previous_split", "annotation_scope", "images", "share_of_split"),
              ((*key, count, f"{count / stats[key[0]]['images']:.8f}")
               for key, count in sorted(source_stats.items())))
    write_csv(staging / "traffic_light_shapes.csv", ("split", "source", "box_shape", "boxes"),
              ((*key, count) for key, count in sorted(light_shapes.items())))
    rows = []
    for split in ("all", *SPLITS):
        counts = stats[split]
        for class_id, name in enumerate(CLASSES):
            boxes = counts[("class_boxes", class_id)]
            images = counts[("class_images", class_id)]
            box_share = boxes / counts["boxes"] if counts["boxes"] else 0.0
            rows.append((split, class_id, name, counts["images"], counts["boxes"], boxes, images,
                         f"{box_share:.8f}", f"{images / counts['images']:.8f}"))
    write_csv(staging / "class_stats.csv",
              ("split", "class_id", "class_name", "total_images", "total_boxes", "class_boxes",
               "class_images", "box_share", "image_prevalence"), rows)

    config = [*(f"{split}: images/{split}" for split in SPLITS), "names:"]
    config.extend(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    (staging / "data.yaml").write_text("\n".join(config) + "\n", encoding="utf-8")


def main() -> None:
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise FileExistsError(f"출력 폴더가 이미 있습니다: {OUTPUT}")
    cv2.setNumThreads(1)
    additions = read_additions()
    print(f"증보 분할 {dict(Counter(item.split for item in additions))}", flush=True)
    records, owners, ids = read_history()
    stems = {item.stem for item in (*records, *additions)}
    if len(stems) != len(records) + len(additions):
        raise ValueError("기존 자료와 증보 매니페스트의 이미지 이름은 중복될 수 없습니다")
    seen = {item.fingerprint for item in records}
    legacy_count = len(records)
    distinct_additions = [item for item in additions if item.source != "coco2017_horizontal"
                          or f"coco128__{item.image.stem}" not in stems]
    with TemporaryDirectory(prefix=".event_detection_", dir=OUTPUT.parent) as temporary:
        staging = Path(temporary)
        for kind in ("images", "labels"):
            for split in SPLITS:
                (staging / kind / split).mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for item, (pixels, labels) in zip(distinct_additions, pool.map(prepare_addition, distinct_additions)):
                item.fingerprint = digest(pixels)
                if item.fingerprint in seen:
                    continue
                seen.add(item.fingerprint)
                write_processed(item, staging, pixels, labels)
                records.append(item)
        print(f"중복 제외 기존 {sum(LEGACY_COUNTS.values()) - legacy_count:,}장, 증보 "
              f"{legacy_count + len(additions) - len(records):,}장", flush=True)
        match_groups(records)
        fixed_test = sum(item.split == "test" for item in records)
        units = (len(records) - fixed_test + 16) // 17
        targets = dict(zip(SPLITS, (16 * units, units, 3 * units)))
        records.extend(choose_official(records, staging, owners, ids, targets))
        assign_legacy_validation(records, targets)
        write_dataset(staging, records)
        staging.rename(OUTPUT)
    print(f"저장 완료 {OUTPUT} {targets}", flush=True)


if __name__ == "__main__":
    main()
