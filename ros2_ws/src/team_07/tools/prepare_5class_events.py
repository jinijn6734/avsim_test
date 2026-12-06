import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from shutil import copyfile
from struct import Struct
from tempfile import TemporaryDirectory

from event_detection_settings import (
    EVENT_5CLASS_CLASSES,
    EVENT_5CLASS_DATA_FOLDER,
    EVENT_CLASSES,
    EVENT_TRAINING_DATA_FOLDER,
)


ROOT = Path(__file__).resolve().parents[4]
SPLITS = ("train", "val", "test")
SOURCE_TO_TARGET = {"0": 0, "1": 1, "2": 2, "3": 3, "4": None, "5": 4, "6": 4}
MANIFEST_COUNTS = ("label_boxes", "removed_crosswalk_boxes", "school_zone_start_boxes", "school_zone_end_boxes")
PNG_IHDR = Struct(">8sI4sIIBBBBB")
PREPROCESSED_PNG = (b"\x89PNG\r\n\x1a\n", 13, b"IHDR", 640, 640, 8, 2, 0, 0)


def validate_preprocessed_image(source: Path) -> None:
    with source.open("rb", buffering=0) as stream:
        header = stream.read(PNG_IHDR.size)
    if len(header) == PNG_IHDR.size:
        ihdr = PNG_IHDR.unpack(header)
        if ihdr[:-1] == PREPROCESSED_PNG and ihdr[-1] in (0, 1):
            return
    raise ValueError(f"640×640 8비트 RGB PNG 형식이 아닙니다. {source}")


def convert_label(source: Path, destination: Path) -> tuple[Counter, Counter]:
    original_boxes = Counter()
    boxes = Counter()
    lines = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or fields[0] not in SOURCE_TO_TARGET:
            raise ValueError(f"7클래스 YOLO 상자 라벨 형식을 확인하세요. {source}:{line_number}")
        original_boxes[int(fields[0])] += 1
        class_id = SOURCE_TO_TARGET[fields[0]]
        if class_id is not None:
            boxes[class_id] += 1
            lines.append(" ".join((str(class_id), *fields[1:])) + "\n")
    destination.write_text("".join(lines), encoding="utf-8")
    return original_boxes, boxes


def write_dataset(source: Path, staging: Path, output: Path, image_mode: str) -> dict[str, Counter]:
    with (source / "class_stats.csv").open(encoding="utf-8-sig", newline="") as stream:
        source_classes = tuple(row["class_name"] for row in csv.DictReader(stream) if row["split"] == "all")
    if source_classes != EVENT_CLASSES:
        raise ValueError(f"7클래스 원본의 클래스 순서를 확인하세요. {source}")

    for split in SPLITS:
        (staging / "images" / split).mkdir(parents=True)
        (staging / "labels" / split).mkdir(parents=True)
    stats = {split: Counter() for split in ("all", *SPLITS)}
    stems = set()
    group_splits = {}
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as input_stream, (
        staging / "manifest.csv"
    ).open("w", encoding="utf-8", newline="") as output_stream:
        reader = csv.DictReader(input_stream)
        if not {"stem", "split", "group", "image", "label"}.issubset(reader.fieldnames or ()):
            raise ValueError("원본 매니페스트에서 이미지·라벨·촬영 그룹 열을 확인하세요.")
        writer = csv.DictWriter(output_stream, fieldnames=[*reader.fieldnames, *MANIFEST_COUNTS])
        writer.writeheader()
        for row in reader:
            stem, split = row["stem"], row["split"]
            image, label = Path(row["image"]), Path(row["label"])
            if (split not in SPLITS or stem != image.stem or stem in stems
                    or image.parent != Path("images") / split
                    or label != Path("labels") / split / f"{stem}.txt"):
                raise ValueError(f"원본 매니페스트의 분할과 이미지·라벨 경로를 확인하세요. {stem}")
            if group_splits.setdefault(row["group"], split) != split:
                raise ValueError(f"원본 매니페스트에서 같은 촬영 그룹이 여러 분할에 있습니다. {row['group']}")
            stems.add(stem)

            source_image = source / image
            if not source_image.is_file():
                raise FileNotFoundError(f"원본 이미지가 없습니다. {source_image}")
            validate_preprocessed_image(source_image)
            if image_mode == "hardlink":
                os.link(source_image.resolve(), staging / image)
            elif image_mode == "copy":
                copyfile(source_image, staging / image)
            else:
                (staging / image).symlink_to(os.path.relpath(source_image, start=(output / image).parent))

            original_boxes, boxes = convert_label(source / label, staging / label)
            box_count = boxes.total()
            for scope in ("all", split):
                counts = stats[scope]
                counts["images"] += 1
                counts["boxes"] += box_count
                counts["empty_labels"] += int(not boxes)
                counts["crosswalk_boxes"] += original_boxes[4]
                for class_id, count in boxes.items():
                    counts["class_boxes", class_id] += count
                    counts["class_images", class_id] += 1
            row.update(zip(MANIFEST_COUNTS, (box_count, original_boxes[4], original_boxes[5], original_boxes[6])))
            writer.writerow(row)

    if any(not stats[split]["images"] for split in SPLITS):
        raise ValueError("원본 매니페스트에 train·val·test 자료가 모두 있어야 합니다.")
    return stats


def write_metadata(staging: Path, stats: dict[str, Counter], source_name: str) -> None:
    config = [*(f"{split}: images/{split}" for split in SPLITS), "names:"]
    config.extend(f"  {index}: {name}" for index, name in enumerate(EVENT_5CLASS_CLASSES))
    (staging / "data.yaml").write_text("\n".join(config) + "\n", encoding="utf-8")

    with (staging / "class_stats.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "class_id", "class_name", "total_images", "total_boxes", "class_boxes",
                         "class_images", "box_share", "image_prevalence"))
        for split, counts in stats.items():
            total_images, total_boxes = counts["images"], counts["boxes"]
            for class_id, name in enumerate(EVENT_5CLASS_CLASSES):
                boxes, images = counts["class_boxes", class_id], counts["class_images", class_id]
                writer.writerow((split, class_id, name, total_images, total_boxes, boxes, images,
                                 f"{boxes / max(1, total_boxes):.8f}", f"{images / total_images:.8f}"))

    split_rows = "\n".join(
        f"| {split} | {counts['images']:,} | {counts['boxes']:,} | {counts['empty_labels']:,} |"
        for split, counts in stats.items()
    )
    class_rows = "\n".join(
        f"| {index} | `{name}` | " + " | ".join(f"{stats[split]['class_boxes', index]:,}" for split in SPLITS) + " |"
        for index, name in enumerate(EVENT_5CLASS_CLASSES)
    )
    (staging / "README.egm.md").write_text(
        f"""# 차량 신호등과 이벤트 검출용 5클래스 데이터

`{source_name}`의 640×640 이미지를 재사용했습니다. 기존 이미지 이름, 촬영 그룹, 80/5/15 분할, 남은 상자의 좌표를 유지했습니다. 이전 `crosswalk` 상자 {stats['all']['crosswalk_boxes']:,}개를 제거하고, 어린이보호구역 시작·해제 표지 상자를 클래스 4 `school_zone_sign`으로 합쳤습니다. 기존 빈 라벨과 횡단보도 상자 제거 후 비게 된 라벨을 함께 보관합니다. [학습 데이터 설정](data.yaml) · [이미지별 원본·라벨과 변환 내역](manifest.csv)

| 분할 | 이미지 | 상자 | 상자 없는 이미지 |
|---|---:|---:|---:|
{split_rows}

| ID | 클래스 | train 상자 | val 상자 | test 상자 |
|---:|---|---:|---:|---:|
{class_rows}

`traffic_light`는 차량 신호기 몸체의 위치를 표시합니다. 점등색은 OpenCV가 판독합니다. `school_zone_sign`은 두 종류의 표지 위치를 같은 이름으로 표시합니다. 기존 시작·해제 상자의 개수와 출처별 주석 범위는 매니페스트에서 확인할 수 있습니다. [클래스별 이미지 및 상자 통계](class_stats.csv)

## 다시 만들기

프로젝트 루트의 `/usr/bin/python3 ros2_ws/src/team_07/tools/prepare_5class_events.py`는 로컬 7클래스 자료를 읽어 새 폴더를 만들고, 이미지는 파일별 상대 링크로 연결합니다. Windows SSD의 7클래스 폴더로 만들려면 `--source`에 WSL에서 보이는 원본 폴더를, `--output`에 같은 SSD의 새 폴더를 지정하고 `--image-mode hardlink`를 사용합니다. 하드 링크는 이미지를 다시 기록하지 않고 같은 파일에 새 이름을 연결합니다. 파일시스템이 이 방식을 지원하지 않으면 `--image-mode copy`로 복사할 수 있습니다.
""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="기존 7클래스 이벤트 자료에서 5클래스 데이터셋을 만듭니다.")
    parser.add_argument("--source", type=Path, default=ROOT / EVENT_TRAINING_DATA_FOLDER, help="기존 7클래스 폴더")
    parser.add_argument("--output", type=Path, default=ROOT / EVENT_5CLASS_DATA_FOLDER, help="새 5클래스 폴더")
    parser.add_argument("--image-mode", choices=("symlink", "hardlink", "copy"), default="symlink",
                        help="이미지 연결 방법 (기본값 symlink)")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.parent.resolve() / args.output.name
    if output.exists() or output.is_symlink() or output.is_relative_to(source):
        parser.error(f"원본 폴더 밖에서 아직 존재하지 않는 폴더를 지정하세요. {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        stats = write_dataset(source, staging, output, args.image_mode)
        write_metadata(staging, stats, source.name)
        staging.rename(output)
    print(f"{output}\n" + ", ".join(f"{split} {stats[split]['images']:,}장" for split in SPLITS))


if __name__ == "__main__":
    main()
