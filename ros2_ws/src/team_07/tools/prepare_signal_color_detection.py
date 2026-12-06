from __future__ import annotations

import csv
import os
import random
import struct
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yaml
from PIL import Image

from event_detection_settings import EVENT_DATA_FOLDER, SIGNAL_COLOR_CLASSES, SIGNAL_COLOR_DATA_FOLDER
from prepare_detection_dataset import normalized_box, xml_box, xml_size
from prepare_event_detection import SEED, SPLITS, write_csv
from preprocess_dataset import ROOT, letterbox_bgr, read_bgr
from team_07.image_preprocessing import IMAGE_SIZE, LetterboxGeometry


BASELINE = ROOT / EVENT_DATA_FOLDER
OUTPUT = ROOT / SIGNAL_COLOR_DATA_FOLDER
S2TLD = ROOT / "datasets/public/traffic_lights/s2tld"
BOSCH = ROOT / "datasets/public/bosch_small_traffic_lights"
BOSCH_FRAMES = ROOT / "datasets/prepared/event_additions/bosch_color_frames.txt"
BDD_MANIFEST = ROOT / "datasets/public/bdd100k/val_color_subset/manifest.csv"
AVSIM_VALIDATION = ROOT / "datasets/prepared/event_additions/avsim_signal_validation/manifest.csv"
VISUAL_STATES = ROOT / "datasets/prepared/event_additions/signal_color_review.csv"
COLOR_IDS = {"red": 3, "yellow": 4, "green": 5}
RED, YELLOW, GREEN = COLOR_IDS.values()
COLOR_SET = set(COLOR_IDS.values())
EVENT_REVIEW_SOURCES = {"assignment_event_examples", "koroad_exam_photos", "wikimedia_mission"}
BOX_SCOPE = "source_bbox:plain traffic light red,yellow,green"


@dataclass
class Scene:
    stem: str
    split: str
    source: str
    group: str
    image: Path
    label: str
    scope: str
    reference: str
    color_reference: str = ""
    frame_index: int | None = None
    raw: bool = False
    aspect_ratio: float = 1.0
    counts: Counter[int] = field(init=False)
    colors: set[int] = field(init=False)
    wide: bool = field(init=False)

    def __post_init__(self) -> None:
        self.label = label_text(dict.fromkeys(row.strip() for row in self.label.splitlines() if row.strip()))
        rows = [row.split() for row in self.label.splitlines() if row.strip()]
        self.counts = Counter(int(row[0]) for row in rows)
        self.colors = self.counts.keys() & COLOR_SET
        self.wide = any(int(row[0]) in COLOR_SET and float(row[3]) * self.aspect_ratio >= 1.5 * float(row[4])
                        for row in rows)


def label_text(rows) -> str:
    return "".join(f"{row}\n" for row in rows)


def color_xml() -> dict[str, Path]:
    paths = {}
    for xml in sorted(S2TLD.rglob("Annotations/*.xml")):
        node = ET.parse(xml).getroot()
        filename = node.findtext("filename", "").strip().replace(":", "_")
        if "1080x1920" in xml.parts:
            source = f"s2tld_1080_{filename[:10]}"
        else:
            source = f"s2tld_720_{xml.parent.parent.name}"
        paths[f"{source}__{Path(filename).stem}"] = xml
    return paths


def s2tld_colors(xml: Path) -> str:
    node = ET.parse(xml).getroot()
    width, height = xml_size(node)
    scale = IMAGE_SIZE / max(width, height)
    resized_width, resized_height = round(width * scale), round(height * scale)
    geometry = LetterboxGeometry(width, height, resized_width, resized_height,
                                 (IMAGE_SIZE - resized_width) // 2, (IMAGE_SIZE - resized_height) // 2)
    boxes = []
    for obj in node.findall("object"):
        state = obj.findtext("name", "").strip().lower()
        if state in COLOR_IDS:
            box = xml_box(obj, COLOR_IDS[state], width, height)
            if box is None:
                raise ValueError(f"S²TLD 색상 상자가 잘못됐습니다 {xml}")
            boxes.append(box.line())
    return geometry.transform_labels(label_text(boxes), "detect")


def read_confirmed_colors() -> dict[str, dict[int, str]]:
    reviewed = defaultdict(dict)
    with VISUAL_STATES.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            reviewed[row["stem"]][int(row["label_line"])] = row["state"]
    return reviewed


def read_baseline() -> list[Scene]:
    xmls = color_xml()
    reviewed = read_confirmed_colors()
    records = []
    skipped = Counter()
    with (BASELINE / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            stem, source, split = row["stem"], row["source"], row["split"]
            image = BASELINE / row["image"]
            text = (BASELINE / row["label"]).read_text(encoding="utf-8")
            kept = []
            generic_count = 0
            number = None
            color_source = ""
            light_labels = ""
            for index, line in enumerate(text.splitlines(), 1):
                class_id, position = line.split(maxsplit=1)
                class_id = int(class_id)
                if class_id == 3:
                    generic_count += 1
                    color = reviewed.get(stem, {}).get(index)
                    if color is not None:
                        kept.append(f"{COLOR_IDS[color]} {position}")
                        color_source = VISUAL_STATES.relative_to(ROOT).as_posix()
                    continue
                kept.append(f"{class_id + 2 if class_id > 3 else class_id} {position}")
            if source.startswith("s2tld_"):
                xml = xmls[stem]
                light_labels = s2tld_colors(xml)
                color_source = xml.relative_to(ROOT).as_posix()
                if source.startswith("s2tld_720_"):
                    number = int(stem.rsplit("__", 1)[-1])
            elif generic_count and source not in EVENT_REVIEW_SOURCES and not color_source:
                skipped[source] += 1
                continue
            scope = row["annotation_scope"]
            if source.startswith("s2tld_"):
                scope = f"{BOX_SCOPE}; legacy partial person/car"
            elif color_source or generic_count:
                scope = f"{scope}; visually confirmed signal colors only"
            records.append(Scene(stem, split, source, row["group"], image,
                                 label_text(kept) + light_labels, scope, row["source_reference"], color_source, number))
    print(f"색이 확인되지 않은 기존 신호 장면 제외 {skipped.total():,}장", flush=True)
    return records


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"PNG 형식이 아닙니다 {path}")
    return struct.unpack(">II", header[16:24])


def read_bosch() -> list[Scene]:
    records = []
    candidates = set(BOSCH_FRAMES.read_text(encoding="utf-8").splitlines())
    for split in ("train", "test"):
        path = BOSCH / f"{split}.yaml"
        with path.open(encoding="utf-8") as stream:
            entries = yaml.load(stream, Loader=yaml.CSafeLoader)
        for entry in entries:
            relative = Path(entry["path"])
            if relative.as_posix() not in candidates:
                continue
            image = BOSCH / relative
            active = [box for box in entry["boxes"] if box["label"] in ("Red", "Yellow", "Green")]
            if not active:
                continue
            width, height = png_size(image)
            lines = []
            for item in active:
                class_id = COLOR_IDS[item["label"].lower()]
                box = normalized_box(class_id, item["x_min"], item["y_min"], item["x_max"], item["y_max"],
                                     width, height)
                if box is None:
                    raise ValueError(f"Bosch 색상 상자가 잘못됐습니다 {image}")
                lines.append(box.line())
            capture = image.parent.name if split == "train" else "official-test-drive"
            stem = f"bosch__{capture}__{image.stem}"
            records.append(Scene(stem, split, "bosch_bstld", f"bosch/{capture}", image, label_text(lines),
                                 BOX_SCOPE, "https://github.com/bosch-ros-pkg/bstld", path.relative_to(ROOT).as_posix(),
                                 int(image.stem), raw=True, aspect_ratio=width / height))
    return records


def read_labeled_images(manifest: Path) -> list[Scene]:
    records = []
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            image = ROOT / row["image"]
            with Image.open(image) as photo:
                width, height = photo.size
            records.append(Scene(row["stem"], row["split_hint"], row["source"], row["group"], image,
                                 (ROOT / row["label"]).read_text(encoding="utf-8"), row["annotation_scope"],
                                 row["source_reference"], row["label"], raw=True, aspect_ratio=width / height))
    return records


def prefer_separated_scenes(rows: list[Scene], widths: dict[str, int]) -> list[Scene]:
    indexes = set()
    retained = []
    ordered = sorted(rows, key=lambda row: (-row.counts[YELLOW], -row.wide, row.stem))
    for row in ordered:
        width = widths.get(row.source)
        if row.frame_index is not None and width:
            window = (row.group, row.frame_index // width)
            if window in indexes:
                continue
            indexes.add(window)
        retained.append(row)
    return retained


def choose_training(rows: list[Scene]) -> list[Scene]:
    mandatory = [row for row in rows if not row.colors or row.source in EVENT_REVIEW_SOURCES
                 or row.color_reference == VISUAL_STATES.relative_to(ROOT).as_posix()]
    mandatory_ids = {row.stem for row in mandatory}
    optional = [row for row in rows if row.stem not in mandatory_ids]
    windows = {"s2tld_720_normal_1": 5, "s2tld_720_normal_2": 5, "bosch_bstld": 24}
    yellow_rows = prefer_separated_scenes([row for row in optional if YELLOW in row.colors], windows)
    counts = Counter()
    for row in (*mandatory, *yellow_rows):
        counts.update(row.counts)
    if min(counts[YELLOW], len(yellow_rows)) <= 0 or max(counts[RED], counts[GREEN]) > counts[YELLOW]:
        raise ValueError(f"노랑 장면을 유지하며 색별 상자를 같은 수로 채울 수 없습니다 {dict(counts)}")
    selected = [*mandatory, *yellow_rows]
    for color in (RED, GREEN):
        pool = prefer_separated_scenes([row for row in optional if row.colors == {color}], windows)
        random.Random(SEED + color).shuffle(pool)
        pool.sort(key=lambda row: not row.wide)
        for row in pool:
            remaining = counts[YELLOW] - counts[color]
            if not remaining:
                break
            if row.counts[color] <= remaining:
                counts.update(row.counts)
                selected.append(row)
        if counts[color] != counts[YELLOW]:
            raise ValueError(f"{SIGNAL_COLOR_CLASSES[color]} 상자를 {counts[YELLOW]}개까지 채울 수 없습니다")
    print(f"train 고유 상자 균형 {dict((name, counts[index]) for name, index in COLOR_IDS.items())}", flush=True)
    return selected


def choose_holdout(rows: list[Scene], count: int) -> list[Scene]:
    rng = random.Random(SEED)
    rng.shuffle(rows)
    return sorted(rows, key=lambda row: (bool(row.counts[7] or row.counts[8]), bool(row.counts[6]),
                                         YELLOW in row.colors, bool(row.counts[2]), bool(row.colors),
                                         row.source != "voc2007_official_test"), reverse=True)[:count]


def choose_records(records: list[Scene]) -> list[Scene]:
    groups = defaultdict(set)
    pools = defaultdict(list)
    if len({row.stem for row in records}) != len(records):
        raise ValueError("색상 자료 목록에 중복 이미지 이름이 있습니다")
    for row in records:
        groups[row.group].add(row.split)
        pools[row.split].append(row)
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("같은 촬영 그룹이 여러 분할에 들어갔습니다")
    train = choose_training(pools["train"])
    test = prefer_separated_scenes(pools["test"], {"bosch_bstld": 60})
    units = min(len(train) // 16, len(pools["val"]), len(test) // 3)
    excess = len(train) - 16 * units
    candidates = sorted((row.stem for row in train if row.source == "voc2007" and not row.colors),
                        reverse=True)
    sim_val = [row for row in pools["val"] if row.source == "avsim_signal_validation"]
    if not units or len(candidates) < excess or len(sim_val) > units:
        raise ValueError("80/5/15를 구성할 평가 사진이 부족합니다")
    trimmed = set(candidates[:excess])
    other_val = [row for row in pools["val"] if row.source != "avsim_signal_validation"]
    return [*(row for row in train if row.stem not in trimmed),
            *sim_val, *choose_holdout(other_val, units - len(sim_val)), *choose_holdout(test, units * 3)]


def write_scene(record: Scene, folder: Path) -> None:
    image = folder / "images" / record.split / f"{record.stem}.png"
    label = folder / "labels" / record.split / f"{record.stem}.txt"
    labels = record.label
    if record.raw:
        rendered, geometry = letterbox_bgr(read_bgr(record.image))
        labels = geometry.transform_labels(labels, "detect")
        if not cv2.imwrite(str(image), rendered, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise ValueError(f"PNG를 저장할 수 없습니다 {image}")
    else:
        image.symlink_to(os.path.relpath(record.image, start=image.parent))
    label.write_text(labels, encoding="utf-8")


def write_stats(folder: Path, records: list[Scene]) -> None:
    boxes = defaultdict(Counter)
    images = defaultdict(Counter)
    sources = Counter()
    shape_counts = defaultdict(Counter)
    for row in records:
        for scope in (row.split, "all"):
            boxes[scope].update(row.counts)
            images[scope].update(row.counts.keys())
        sources[(row.split, row.source)] += 1
        for line in row.label.splitlines():
            class_id, _, _, width, height = line.split()
            if int(class_id) in COLOR_SET and float(width) * row.aspect_ratio >= 1.5 * float(height):
                shape_counts[row.split][int(class_id)] += 1
    counts = Counter(row.split for row in records)
    manifest = ((row.stem, row.split, row.source, row.group, f"images/{row.split}/{row.stem}.png",
                 f"labels/{row.split}/{row.stem}.txt", row.image.relative_to(ROOT),
                 row.scope, row.reference, row.color_reference) for row in records)
    write_csv(folder / "manifest.csv", ("stem", "split", "source", "group", "image", "label", "source_image",
                                         "annotation_scope", "source_reference", "color_reference"), manifest)
    write_csv(folder / "source_stats.csv", ("split", "source", "images"),
              ((*key, count) for key, count in sorted(sources.items())))
    valid = set(range(len(SIGNAL_COLOR_CLASSES)))
    for split in SPLITS:
        if not valid <= boxes[split].keys():
            raise ValueError(f"{split}에 양성 데이터가 없는 클래스가 있습니다 {valid - boxes[split].keys()}")
    counts["all"] = len(records)
    report = []
    for split in ("all", *SPLITS):
        signal_count = sum(boxes[split][class_id] for class_id in COLOR_SET)
        for class_id, name in enumerate(SIGNAL_COLOR_CLASSES):
            count = boxes[split][class_id]
            horizontal = ""
            if class_id in COLOR_SET:
                horizontal = (sum(shape_counts[key][class_id] for key in SPLITS) if split == "all"
                              else shape_counts[split][class_id])
            report.append((split, name, counts[split], images[split][class_id], count,
                           f"{count / boxes[split].total():.8f}",
                           f"{count / signal_count:.8f}" if class_id in COLOR_SET else "", horizontal))
    write_csv(folder / "class_stats.csv", ("split", "class_name", "total_images", "positive_images", "boxes",
                                            "share_of_all_boxes", "share_of_signal_boxes", "horizontal_boxes"), report)
    config = [*(f"{split}: images/{split}" for split in SPLITS), "names:"]
    config.extend(f"  {index}: {name}" for index, name in enumerate(SIGNAL_COLOR_CLASSES))
    (folder / "data.yaml").write_text(label_text(config), encoding="utf-8")


def write_balanced_evaluation(folder: Path, records: list[Scene]) -> None:
    pools = defaultdict(list)
    for row in records:
        if row.split != "train" and row.colors:
            pools[row.split].append(row)
    index = []
    for split in ("val", "test"):
        pool = pools[split]
        selected = [row for row in pool if YELLOW in row.colors or row.source == "avsim_signal_validation"]
        mandatory = {row.stem for row in selected}
        counts = Counter()
        for row in selected:
            counts.update(row.counts)
        target = counts[YELLOW]
        random.Random(SEED).shuffle(pool)
        for class_id in (RED, GREEN):
            for row in pool:
                if counts[class_id] == target:
                    break
                if (row.stem not in mandatory and row.colors == {class_id}
                        and row.counts[class_id] <= target - counts[class_id]):
                    selected.append(row)
                    counts.update(row.counts)
        if not target or any(counts[class_id] != target for class_id in COLOR_SET):
            actual = {SIGNAL_COLOR_CLASSES[class_id]: counts[class_id] for class_id in COLOR_SET}
            raise ValueError(f"{split} 진단용 전체 프레임의 색 상자 수를 맞출 수 없습니다 {actual}")
        for row in sorted(selected, key=lambda item: item.stem):
            index.append((split, row.stem, f"images/{split}/{row.stem}.png", f"labels/{split}/{row.stem}.txt",
                          row.group, row.source, row.counts[RED], row.counts[YELLOW], row.counts[GREEN]))
    write_csv(folder / "balanced_color_evaluation.csv", ("split", "stem", "image", "label", "group", "source",
                                                        "red_boxes", "yellow_boxes", "green_boxes"), index)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"출력 폴더가 이미 있습니다 {OUTPUT}")
    cv2.setNumThreads(1)
    baseline, bosch = read_baseline(), read_bosch()
    bdd, avsim = read_labeled_images(BDD_MANIFEST), read_labeled_images(AVSIM_VALIDATION)
    print(f"선택 후보 기존 {len(baseline):,}장, Bosch {len(bosch):,}장, BDD100K {len(bdd):,}장, "
          f"AVSim {len(avsim):,}장", flush=True)
    records = sorted(choose_records([*baseline, *bosch, *bdd, *avsim]), key=lambda row: (row.split, row.stem))
    with TemporaryDirectory(prefix=".signal_color_", dir=OUTPUT.parent) as temporary:
        folder = Path(temporary)
        for split in SPLITS:
            for kind in ("images", "labels"):
                (folder / kind / split).mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(write_scene, records, repeat(folder)):
                pass
        write_stats(folder, records)
        write_balanced_evaluation(folder, records)
        folder.rename(OUTPUT)
    print(f"색상 학습 분할 {dict(Counter(row.split for row in records))}", flush=True)


if __name__ == "__main__":
    main()
