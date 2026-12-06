#!/usr/bin/env python3
"""Prepare a four-class YOLO dataset from the project's downloaded sources."""

from __future__ import annotations

import math
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "datasets/prepared/detection"
WEIGHTS = ROOT / "ros2_ws/src/team_07/models/yolo26s.pt"
CLASSES = ("person", "car", "traffic_cone", "traffic_light")
PREDICT_CONFIDENCE = 0.60
PREDICT_IMAGE_SIZE = 640
GT_OVERLAP_IOA = 0.50
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
PSEUDO_CLASSES = {
    "coco128": set(),
    "voc2007": {3},
    "pennfudan": {1, 3},
    "tracon": {0, 1, 3},
    "cones_extra": {0, 1, 3},
}


@dataclass(frozen=True)
class Box:
    class_id: int
    cx: float
    cy: float
    width: float
    height: float

    def line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.width:.6f} {self.height:.6f}"


@dataclass
class ImageRecord:
    source: str
    split: str
    image: Path
    gt: list[Box] = field(default_factory=list)
    predicted: list[Box] = field(default_factory=list)
    reviewed: list[Box] = field(default_factory=list)


def normalized_box(class_id: int, x0: float, y0: float, x1: float, y1: float,
                   image_width: int, image_height: int) -> Box | None:
    """Convert pixel-edge coordinates to a clipped YOLO box."""
    x0 = min(max(x0, 0.0), float(image_width))
    x1 = min(max(x1, 0.0), float(image_width))
    y0 = min(max(y0, 0.0), float(image_height))
    y1 = min(max(y1, 0.0), float(image_height))
    if image_width <= 0 or image_height <= 0 or x1 <= x0 or y1 <= y0:
        return None
    return Box(class_id, (x0 + x1) / (2 * image_width),
               (y0 + y1) / (2 * image_height),
               (x1 - x0) / image_width, (y1 - y0) / image_height)


def pascal_box(class_id: int, xmin: int, ymin: int, xmax: int, ymax: int,
               image_width: int, image_height: int) -> Box | None:
    # Pascal/Penn coordinates are 1-based inclusive; convert to 0-based pixel edges.
    return normalized_box(class_id, xmin - 1, ymin - 1, xmax, ymax,
                         image_width, image_height)


def image_map(folder: Path) -> dict[str, Path]:
    images = {}
    if folder.is_dir():
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                key = path.stem.casefold()
                if key in images:
                    raise RuntimeError(f"중복 이미지 이름: {images[key]} / {path}")
                images[key] = path
    return images


def xml_size(root: ET.Element) -> tuple[int, int]:
    size = root.find("size")
    if size is None:
        raise ValueError("XML에 size 항목이 없습니다")
    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError("XML 이미지 크기가 올바르지 않습니다")
    return width, height


def xml_box(obj: ET.Element, class_id: int, width: int, height: int) -> Box | None:
    bounds = obj.find("bndbox")
    if bounds is None:
        return None
    return pascal_box(class_id,
                      int(bounds.findtext("xmin", "0")),
                      int(bounds.findtext("ymin", "0")),
                      int(bounds.findtext("xmax", "0")),
                      int(bounds.findtext("ymax", "0")), width, height)


def parse_yolo_box(row: str, class_id_map: dict[int, int]) -> Box | None:
    fields = row.split()
    if len(fields) != 5:
        raise ValueError(f"YOLO 라벨 형식 오류: {row!r}")
    old_class = int(fields[0])
    if old_class not in class_id_map:
        return None
    cx, cy, width, height = (float(value) for value in fields[1:])
    if not all(math.isfinite(value) for value in (cx, cy, width, height)):
        raise ValueError(f"YOLO 라벨 좌표가 유한수가 아닙니다: {row!r}")
    if width <= 0 or height <= 0:
        return None
    return Box(class_id_map[old_class], min(max(cx, 0.0), 1.0),
               min(max(cy, 0.0), 1.0), min(width, 1.0), min(height, 1.0))


def read_coco128(records: list[ImageRecord]) -> None:
    base = ROOT / "datasets/public/people_vehicles/coco128"
    images = base / "images/train2017"
    labels = base / "labels/train2017"
    class_map = {0: 0, 2: 1, 9: 3}
    for image in sorted(images.iterdir()):
        if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label = labels / f"{image.stem}.txt"
        if not label.is_file():
            print(f"COCO128 대응 라벨 없는 이미지 제외: {image.name}", flush=True)
            continue
        gt = [box for line in label.read_text().splitlines()
              if line.strip() and (box := parse_yolo_box(line, class_map)) is not None]
        records.append(ImageRecord("coco128", "train", image, gt))


def read_penn_fudan(records: list[ImageRecord]) -> None:
    base = ROOT / "datasets/public/people_vehicles/PennFudanPed"
    images = image_map(base / "PNGImages")
    annotation_dir = base / "Annotation"
    size_pattern = re.compile(r"Image size \(X x Y x C\) : (\d+) x (\d+) x (\d+)")
    box_pattern = re.compile(r"^Bounding box for object \d+.*?:\s*\((\d+),\s*(\d+)\)\s*-\s*\((\d+),\s*(\d+)\)", re.M)
    detail_pattern = re.compile(r"^# Details for pedestrian \d+", re.M)
    for annotation in sorted(annotation_dir.glob("*.txt")):
        text = annotation.read_text(errors="replace")
        size = size_pattern.search(text)
        if not size:
            raise ValueError(f"PennFudan 크기 정보 없음: {annotation}")
        width, height = int(size.group(1)), int(size.group(2))
        image = images.get(annotation.stem.casefold())
        if image is None:
            raise FileNotFoundError(f"PennFudan 이미지 없음: {annotation.stem}")
        boxes = [pascal_box(0, *(int(value) for value in match.groups()), width, height)
                 for match in box_pattern.finditer(text)]
        boxes = [box for box in boxes if box is not None]
        details = len(detail_pattern.findall(text))
        if details != len(boxes):
            raise ValueError(f"PennFudan 객체 상세/bbox 수 불일치: {annotation}")
        records.append(ImageRecord("pennfudan", "train", image, boxes))


def read_voc2007(records: list[ImageRecord]) -> None:
    base = ROOT / "datasets/public/people_vehicles/VOCdevkit/VOC2007"
    sets = base / "ImageSets/Main"
    train_ids = set((sets / "train.txt").read_text().split())
    val_ids = set((sets / "val.txt").read_text().split())
    trainval_ids = set((sets / "trainval.txt").read_text().split())
    if train_ids & val_ids or train_ids | val_ids != trainval_ids:
        raise ValueError("VOC2007 train/val이 공식 trainval 목록과 맞지 않습니다")
    images = image_map(base / "JPEGImages")
    for split, ids in (("train", train_ids), ("val", val_ids)):
        for image_id in sorted(ids):
            image = images.get(image_id.casefold())
            annotation = base / "Annotations" / f"{image_id}.xml"
            if image is None or not annotation.is_file():
                raise FileNotFoundError(f"VOC2007 이미지/XML 없음: {image_id}")
            root = ET.parse(annotation).getroot()
            width, height = xml_size(root)
            gt = []
            for obj in root.findall("object"):
                label = obj.findtext("name", "").strip().lower()
                class_id = {"person": 0, "car": 1}.get(label)
                if class_id is not None:
                    box = xml_box(obj, class_id, width, height)
                    if box is not None:
                        gt.append(box)
            records.append(ImageRecord("voc2007", split, image, gt))


def read_tracon(records: list[ImageRecord]) -> None:
    base = ROOT / "datasets/public/cones/Cone-Detection-main/TraCon_dataset"
    for split in ("train", "val", "test"):
        images = base / "images" / split
        labels = base / "labels" / split
        for image in sorted(images.iterdir()):
            if not image.is_file() or image.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label = labels / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(f"TraCon 라벨 없음: {label}")
            gt = [box for line in label.read_text().splitlines()
                  if line.strip() and (box := parse_yolo_box(line, {0: 2})) is not None]
            records.append(ImageRecord("tracon", split, image, gt))


def read_extra_cones(records: list[ImageRecord]) -> None:
    base = ROOT / "datasets/public/cones_extra/realtime_cone_detection/VOC2007"
    images = image_map(base / "JPEGImages")
    for annotation in sorted((base / "Annotations").glob("*.xml")):
        image = images.get(annotation.stem.casefold())
        if image is None:
            raise FileNotFoundError(f"추가 콘 이미지 없음: {annotation.stem}")
        root = ET.parse(annotation).getroot()
        width, height = xml_size(root)
        gt = []
        for obj in root.findall("object"):
            name = obj.findtext("name", "").strip().lower().replace("_", "")
            if name in {"cone", "trafficcone"}:
                box = xml_box(obj, 2, width, height)
                if box is not None:
                    gt.append(box)
        records.append(ImageRecord("cones_extra", "train", image, gt))


def read_s2tld(records: list[ImageRecord]) -> None:
    base = ROOT / "datasets/public/traffic_lights/s2tld"
    date_split = {"2020-03-30": "val", "2020-04-04": "test"}
    light_names = {"red", "yellow", "green", "off", "wait_on"}
    for annotation in sorted(base.rglob("Annotations/*.xml")):
        root = ET.parse(annotation).getroot()
        # S2TLD XML retains colons, while the distributed image filenames use underscores.
        filename = root.findtext("filename", "").strip().replace(":", "_")
        image = annotation.parent.parent / "JPEGImages" / filename
        if not image.is_file():
            raise FileNotFoundError(f"S2TLD 이미지 없음: {image}")
        width, height = xml_size(root)
        relative = annotation.relative_to(base)
        if "1080x1920" in relative.parts:
            date = Path(filename).stem[:10]
            split = date_split.get(date)
            if split is None:
                raise ValueError(f"S2TLD 1080 날짜 그룹 미정의: {filename}")
            source = f"s2tld_1080_{date}"
        else:
            split = "train"
            sequence = annotation.parent.parent.name
            source = f"s2tld_720_{sequence}"
        gt = []
        for obj in root.findall("object"):
            if obj.findtext("name", "").strip().lower() in light_names:
                box = xml_box(obj, 3, width, height)
                if box is not None:
                    gt.append(box)
        record = ImageRecord(source, split, image, gt)
        if source == "s2tld_720_normal_1" and image.stem == "000000":
            # Visual review found two passenger cars omitted by YOLO26s.
            # Keep these distinct from source GT and model-generated pseudo labels.
            reviewed = (
                normalized_box(1, 390, 339, 455, 397, width, height),
                normalized_box(1, 407, 324, 455, 360, width, height),
            )
            if any(box is None for box in reviewed):
                raise ValueError(f"S²TLD 수동 보완 좌표 오류: {filename}")
            record.reviewed.extend(box for box in reviewed if box is not None)
        records.append(record)


def collect_records() -> list[ImageRecord]:
    records: list[ImageRecord] = []
    read_coco128(records)
    read_penn_fudan(records)
    read_voc2007(records)
    read_tracon(records)
    read_extra_cones(records)
    read_s2tld(records)
    if not records:
        raise RuntimeError("대상 이미지가 없습니다")
    if any(record.split not in {"train", "val", "test"} for record in records):
        raise ValueError("지원하지 않는 split이 있습니다")
    return records


def intersection_over_smaller(a: Box, b: Box) -> float:
    ax0, ay0 = a.cx - a.width / 2, a.cy - a.height / 2
    ax1, ay1 = a.cx + a.width / 2, a.cy + a.height / 2
    bx0, by0 = b.cx - b.width / 2, b.cy - b.height / 2
    bx1, by1 = b.cx + b.width / 2, b.cy + b.height / 2
    intersection = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(0.0, min(ay1, by1) - max(ay0, by0))
    smaller_area = min(a.width * a.height, b.width * b.height)
    return intersection / smaller_area if smaller_area > 0 else 0.0


def allowed_pseudo_classes(source: str) -> set[int]:
    if source.startswith("s2tld_"):
        return {0, 1}
    return PSEUDO_CLASSES[source]


def run_pseudolabeling(records: list[ImageRecord]) -> tuple[int, int]:
    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"YOLO 가중치 파일이 없습니다: {WEIGHTS}")
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/avsim-yolo-config"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["MPLCONFIGDIR"] = "/tmp/avsim-matplotlib"
    try:
        import torch
        from ultralytics import YOLO
    except ImportError as error:
        raise RuntimeError(".venv-yolo 환경에서 ultralytics와 torch가 필요합니다") from error
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU를 찾지 못했습니다. .venv-yolo의 GPU 환경을 확인하세요")
    total_memory = torch.cuda.get_device_properties(0).total_memory
    memory_limit = min(3_000_000_000, total_memory)
    torch.cuda.set_per_process_memory_fraction(memory_limit / total_memory, 0)
    torch.cuda.reset_peak_memory_stats(0)
    model = YOLO(str(WEIGHTS))
    names = model.names
    name_at = lambda index: str(names[index] if isinstance(names, (list, tuple)) else names[index]).lower().replace("_", " ")
    expected = {0: "person", 2: "car", 9: "traffic light"}
    if any(name_at(index) != name for index, name in expected.items()):
        raise RuntimeError(f"YOLO 가중치의 COCO 클래스 구성이 예상과 다릅니다: {names}")

    class_map = {0: 0, 2: 1, 9: 3}
    started = time.monotonic()
    total = len(records)
    for index, record in enumerate(records, start=1):
        allowed = allowed_pseudo_classes(record.source)
        model_classes = [model_id for model_id, target_id in class_map.items()
                         if target_id in allowed]
        if model_classes:
            results = model.predict(source=str(record.image), imgsz=PREDICT_IMAGE_SIZE,
                                    conf=PREDICT_CONFIDENCE, classes=model_classes,
                                    device=0, quantize=16, rect=True, augment=False,
                                    compile=False, verbose=False, save=False)
            result = results[0]
            if result.boxes is not None:
                height, width = result.orig_shape
                for prediction in result.boxes:
                    model_class = int(prediction.cls.item())
                    coords = prediction.xyxy[0].tolist()
                    box = normalized_box(class_map[model_class], *coords, width, height)
                    if box is None:
                        continue
                    duplicate_label = any(existing.class_id == box.class_id and
                                          intersection_over_smaller(existing, box) >= GT_OVERLAP_IOA
                                          for existing in record.gt + record.reviewed)
                    if not duplicate_label:
                        record.predicted.append(box)
        if index % 25 == 0 or index == total:
            elapsed = time.monotonic() - started
            print(f"자동 라벨 {index}/{total}장, {elapsed:.1f}초", flush=True)
    peak_allocated = torch.cuda.max_memory_allocated(0)
    peak_reserved = torch.cuda.max_memory_reserved(0)
    print(f"PyTorch peak VRAM: allocated {peak_allocated / 1e9:.2f} GB, "
          f"reserved {peak_reserved / 1e9:.2f} GB; allocator cap {memory_limit / 1e9:.2f} GB",
          flush=True)
    del model
    torch.cuda.empty_cache()
    return peak_allocated, peak_reserved


def write_dataset(records: list[ImageRecord], gpu_peak: tuple[int, int]) -> None:
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    source_images: Counter[str] = Counter()
    split_images: Counter[str] = Counter()
    box_counts: Counter[tuple[str, int, str]] = Counter()
    reviewed_counts: Counter[tuple[str, int]] = Counter()
    for record in records:
        output_name = f"{record.source}__{record.image.stem}{record.image.suffix.lower()}"
        image_link = OUT / "images" / record.split / output_name
        label_path = OUT / "labels" / record.split / f"{Path(output_name).stem}.txt"
        if image_link.exists() or image_link.is_symlink() or label_path.exists():
            raise FileExistsError(f"출력 파일 이름 충돌: {output_name}")
        image_link.symlink_to(os.path.relpath(record.image, image_link.parent))
        boxes = record.gt + record.predicted + record.reviewed
        label_path.write_text("".join(f"{box.line()}\n" for box in boxes), encoding="utf-8")
        source_images[record.source] += 1
        split_images[record.split] += 1
        for box in record.gt:
            box_counts[(record.source, box.class_id, "GT")] += 1
        for box in record.predicted:
            box_counts[(record.source, box.class_id, "자동예측")] += 1
        for box in record.reviewed:
            reviewed_counts[(record.source, box.class_id)] += 1

    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {index}: {name}\n" for index, name in enumerate(CLASSES)),
        encoding="utf-8")
    (OUT / "README.md").write_text(
        build_readme(source_images, split_images, box_counts, gpu_peak, reviewed_counts), encoding="utf-8")


def build_readme(source_images: Counter[str], split_images: Counter[str],
                 box_counts: Counter[tuple[str, int, str]],
                 gpu_peak: tuple[int, int],
                 reviewed_counts: Counter[tuple[str, int]]) -> str:
    rows = []
    for source in sorted(source_images):
        for class_id, class_name in enumerate(CLASSES):
            gt = box_counts[(source, class_id, "GT")]
            pseudo = box_counts[(source, class_id, "자동예측")]
            rows.append(f"| {source} | {class_name} | {gt:,} | {pseudo:,} |")
    return f"""# YOLO 검출 데이터셋 준비본

이 폴더는 `prepare_detection_dataset.py`가 공개 원본의 정답 상자를 4개 클래스로 변환하고, YOLO26s의 자동 예측을 보완해 만든 자료입니다. `images/`는 중복 저장을 줄이도록 원본 이미지에 심볼릭 링크로 연결합니다. 링크된 이미지를 편집하지 마세요. 이 폴더에는 이미지 복사본을 저장하지 않으며 원본 라벨은 각 `datasets/public/` 경로에 그대로 보존됩니다.

## 클래스

| 번호 | 클래스 |
|---:|---|
| 0 | person |
| 1 | car |
| 2 | traffic_cone |
| 3 | traffic_light |

## 원본 선택 및 분할

| 원본 | 사용한 정답 | 준비본 분할 |
|---|---|---|
| COCO128 | COCO id 0 person, 2 car, 9 traffic light만 변환. 세 클래스 모두 GT만 사용. 대응 라벨이 없는 이미지 2장은 제외 | 원본이 단일 trainval이므로 train |
| PennFudanPed | Annotation의 사람 bbox. person은 GT만, car/traffic_light는 자동 예측 보완 | train |
| VOC2007 | XML의 person, car만 사용. 이 두 클래스는 GT만, traffic_light는 자동 예측 보완 | 공식 `train.txt`와 `val.txt` |
| TraCon | 원본 YOLO cone 라벨. cone은 GT만, person/car/traffic_light는 자동 예측 보완 | 원본 train/val/test 유지 |
| RealtimeConeDetection | VOC `cone`/`trafficcone` 라벨. cone은 GT만, person/car/traffic_light는 자동 예측 보완 | 원본에 독립 분할이 없어 train |
| S²TLD | red, yellow, green, off, wait_on 상자를 traffic_light 하나로 통합. 신호등은 GT만, person/car는 자동 예측 보완 | 720×1280 sequence 폴더는 train. 1080×1920의 2020-03-30은 val, 2020-04-04는 test로 날짜 그룹을 분리 |

`datasets/docs_samples/`는 소수의 참고 초안이므로 학습 데이터에 합치지 않았습니다. 보호구역 시작/해제 표지와 붉은 노면은 신뢰할 만한 정답 데이터가 부족해 클래스로 만들지 않았고, 이 자료에 대해 모델 자동 라벨도 생성하지 않습니다.

## 자동 예측 및 사용 제한

YOLO26s는 보완이 필요한 원본에 한해 이미지 한 장씩, `imgsz=640`, FP16, CUDA device 0, confidence 0.60으로 실행했습니다. PyTorch allocator 요청량은 최대 3,000,000,000 bytes로 설정했습니다. 관측한 PyTorch peak는 allocated {gpu_peak[0] / 1e9:.2f} GB, reserved {gpu_peak[1] / 1e9:.2f} GB입니다. 이는 CUDA 문맥 등 PyTorch 외부 메모리까지 포함한 프로세스 전체 사용량이 아닙니다. 원본이 이미 GT를 제공하는 클래스에는 그 클래스의 예측을 추가하지 않습니다. COCO의 person/car/traffic light만 예측에 사용했습니다. traffic cone은 사전학습 모델에 해당 클래스가 없으므로 공개 원본 정답만 사용했습니다. 같은 클래스의 예측 상자가 두 상자 중 작은 면적을 기준으로 50% 이상 겹치면 중복으로 보고 추가하지 않았습니다.

자동 예측은 사람이 검수한 정답이 아니라 pseudo-label입니다. `val` 또는 `test`에 자동 예측이 포함된 항목은 임시 평가용 라벨이며, 최종 학술 성능 수치 산출에 사용하지 마세요. 원본 GT 평가 자료는 `datasets/public/`의 원본 이미지·라벨로 보존돼 있습니다. 이 준비본은 supervised fine-tuning 시작 자료이며, 예측 상자의 정답 여부를 보장하지 않습니다.

## 시각 대조로 보완한 상자

| 원본 이미지 | 클래스 | 수동 보완 상자 |
|---|---|---:|
""" + "\n".join(
        f"| {source}__000000.jpg | {CLASSES[class_id]} | {count} |"
        for (source, class_id), count in sorted(reviewed_counts.items())
    ) + f"""

위 보완 상자는 원본 이미지에서 누락된 물체를 직접 확인해 추가한 자료입니다. 공개 원본의 GT나 YOLO 자동 예측 수에 합산하지 않습니다.

## 이미지 수

| 분할 | 이미지 수 |
|---|---:|
| train | {split_images['train']:,} |
| val | {split_images['val']:,} |
| test | {split_images['test']:,} |
| 전체 | {sum(split_images.values()):,} |

## 소스별 이미지 수와 클래스별 상자 수

| 원본 | 이미지 수 | 클래스 | GT 상자 | 자동 예측 상자 |
|---|---:|---|---:|---:|
""" + "\n".join(
        f"| {source} | {source_images[source]:,} | {class_name} | "
        f"{box_counts[(source, class_id, 'GT')]:,} | "
        f"{box_counts[(source, class_id, '자동예측')]:,} |"
        for source in sorted(source_images)
        for class_id, class_name in enumerate(CLASSES)
    ) + "\n"


def main() -> int:
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"출력 폴더가 비어 있지 않습니다. 기존 결과를 먼저 정리하세요: {OUT}")
    records = collect_records()
    print(f"원본 이미지 {len(records):,}장 준비, split별: " + ", ".join(
        f"{split} {sum(record.split == split for record in records):,}장"
        for split in ("train", "val", "test")), flush=True)
    gpu_peak = run_pseudolabeling(records)
    write_dataset(records, gpu_peak)
    print(f"데이터셋 준비 완료: {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"데이터셋 준비 실패: {error}", file=sys.stderr, flush=True)
        raise
