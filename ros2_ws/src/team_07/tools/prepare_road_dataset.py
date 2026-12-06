#!/usr/bin/env python3
"""Convert the existing CamVid and KITTI road masks to YOLO segmentation labels."""

from collections import defaultdict
from pathlib import Path
import errno
import os
import re

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[4]
CAMVID_IMAGES = ROOT / "datasets/public/roads/camvid/images/701_StillsRaw_full"
CAMVID_MASKS = ROOT / "datasets/public/roads/camvid/labels"
CAMVID_PALETTE = ROOT / "datasets/public/roads/camvid/label_colors.txt"
KITTI_ROOT = ROOT / "datasets/public/roads/kitti-road/data_road/training"
KITTI_IMAGES = KITTI_ROOT / "image_2"
KITTI_MASKS = KITTI_ROOT / "gt_image_2"
OUTPUT = ROOT / "datasets/prepared/road_segmentation"

CAMVID_VAL_SEQUENCE = "0006R0"
KITTI_VAL_PREFIX = "umm"
KITTI_ROAD_RGB = (255, 0, 255)
MIN_CONTOUR_FRAME_RATIO = 0.001
POLYGON_EPSILON_PERIMETER_RATIO = 0.001


def camvid_road_bgr():
    for line in CAMVID_PALETTE.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[-1] == "Road":
            return tuple(reversed(tuple(map(int, fields[:3]))))
    raise ValueError(f"Road color is missing from {CAMVID_PALETTE}")


def camvid_sequence_and_frame(stem):
    match = re.fullmatch(r"(.+?)_(?:f)?(\d+)", stem)
    if not match:
        raise ValueError(f"Unrecognized CamVid frame name: {stem}")
    return match.group(1), int(match.group(2))


def ensure_image_link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if os.path.samefile(source, destination):
            return
        raise FileExistsError(f"Refusing to replace existing image: {destination}")
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EACCES, errno.EPERM, errno.EMLINK):
            raise
        destination.symlink_to(os.path.relpath(source, destination.parent))


def road_contours(mask_image, road_bgr):
    color = np.asarray(road_bgr, dtype=np.uint8)
    binary = cv2.inRange(mask_image, color, color)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = binary.shape[0] * binary.shape[1] * MIN_CONTOUR_FRAME_RATIO
    contours = sorted(
        (contour for contour in contours if cv2.contourArea(contour) >= min_area),
        key=cv2.contourArea,
        reverse=True,
    )
    polygons = []
    for contour in contours:
        epsilon = POLYGON_EPSILON_PERIMETER_RATIO * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True)
        if len(polygon) >= 3:
            polygons.append(polygon)
    return binary, polygons


def label_text(polygons, width, height):
    lines = []
    for polygon in polygons:
        coordinates = polygon.reshape(-1, 2)
        points = " ".join(
            f"{x / width:.6f} {y / height:.6f}" for x, y in coordinates
        )
        lines.append(f"0 {points}")
    return "\n".join(lines) + ("\n" if lines else "")


def write_overlay(image_path, polygons, destination):
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    selected = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillPoly(selected, polygons, 255)
    tint = np.zeros_like(image)
    tint[:] = (40, 210, 40)
    blended = cv2.addWeighted(image, 0.68, tint, 0.32, 0)
    overlay = image.copy()
    overlay[selected != 0] = blended[selected != 0]
    cv2.drawContours(overlay, polygons, -1, (0, 255, 255), 2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Could not write overlay: {destination}")


def source_rows():
    rows = []
    camvid_images = sorted(CAMVID_IMAGES.glob("*.png"))
    expected_camvid_masks = {f"{image.stem}_L.png" for image in camvid_images}
    actual_camvid_masks = {path.name for path in CAMVID_MASKS.glob("*_L.png")}
    if not camvid_images or expected_camvid_masks != actual_camvid_masks:
        raise FileNotFoundError("CamVid images and *_L.png masks do not match")
    for image in camvid_images:
        sequence, frame = camvid_sequence_and_frame(image.stem)
        rows.append(
            ("camvid", image, CAMVID_MASKS / f"{image.stem}_L.png", sequence, frame, f"camvid_{image.name}")
        )

    kitti_images = sorted(KITTI_IMAGES.glob("*.png"))
    expected_kitti_masks = {
        f"{image.stem.rsplit('_', 1)[0]}_road_{image.stem.rsplit('_', 1)[1]}.png"
        for image in kitti_images
    }
    actual_kitti_masks = {path.name for path in KITTI_MASKS.glob("*_road_*.png")}
    if not kitti_images or expected_kitti_masks != actual_kitti_masks:
        raise FileNotFoundError("KITTI training images and *_road_*.png masks do not match")
    for image in kitti_images:
        prefix, frame = image.stem.rsplit("_", 1)
        rows.append(
            ("kitti", image, KITTI_MASKS / f"{prefix}_road_{frame}.png", prefix, int(frame), f"kitti_{image.name}")
        )
    return sorted(rows, key=lambda row: (row[0], row[3], row[4]))


def split_for(source, group):
    if source == "camvid":
        return "val" if group == CAMVID_VAL_SEQUENCE else "train"
    return "val" if group == KITTI_VAL_PREFIX else "train"


def write_dataset_files(stats, overlays_bytes):
    (OUTPUT / "data.yaml").write_text(
        f"path: {OUTPUT}\ntrain: images/train\nval: images/val\nnc: 1\nnames: ['road']\n",
        encoding="utf-8",
    )
    camvid = stats["camvid"]
    kitti = stats["kitti"]
    total_labels_bytes = sum(part["label_bytes"] for source in stats.values() for part in source.values())
    readme = f"""# 일반 도로 segmentation 준비 자료

이 폴더는 기존 공개 마스크를 YOLO segmentation 텍스트 라벨로 옮긴 학습 자료입니다. 학습이나 모델 추론은 수행하지 않았습니다. `data.yaml`의 클래스는 `road` 하나이며, 어린이보호구역의 붉은 노면 클래스가 아닙니다.

## 원본과 선택한 픽셀

| 원본 | 입력 이미지 / 정답 마스크 | 선택한 도로 색 | 준비 장수 |
|---|---|---|---:|
| CamVid | `datasets/public/roads/camvid/images/701_StillsRaw_full/`, `labels/` | 원본 `label_colors.txt`의 `Road` RGB 128, 64, 128 | {camvid['train']['images'] + camvid['val']['images']} |
| KITTI Road | `datasets/public/roads/kitti-road/data_road/training/image_2/`, `gt_image_2/` | `*_road_*.png`의 RGB 255, 0, 255 | {kitti['train']['images'] + kitti['val']['images']} |

CamVid의 다른 클래스는 합치지 않았습니다. KITTI는 `_road_` 정답만 사용하며 `_lane_` 마스크와 정답이 공개되지 않은 `testing/image_2/` 290장은 제외했습니다. KITTI의 비도로·무효 색상은 도로 폴리곤으로 내보내지 않습니다. YOLO 텍스트는 픽셀별 ignore 영역을 표현하지 못하므로 이 변환에서 무효 색상은 학습 시 배경으로 취급될 수 있습니다.

## train / val 분리

프레임별 무작위 분할을 하지 않았습니다. CamVid는 원래 파일명의 카메라 시퀀스 접두사를 유지해 `{CAMVID_VAL_SEQUENCE}` 전체를 val로 두고, 나머지를 train으로 뒀습니다. KITTI는 원래 파일명 접두사/도로 유형별 분할 그룹을 유지해 `{KITTI_VAL_PREFIX}` 전체를 val로 두고, 나머지를 train으로 뒀습니다. KITTI 접두사가 연속 촬영 시퀀스를 뜻한다고 가정하지 않았습니다.

| 자료 | train 이미지 / 마스크 | val 이미지 / 마스크 |
|---|---:|---:|
| CamVid | {camvid['train']['images']} | {camvid['val']['images']} |
| KITTI Road | {kitti['train']['images']} | {kitti['val']['images']} |
| 합계 | {camvid['train']['images'] + kitti['train']['images']} | {camvid['val']['images'] + kitti['val']['images']} |

## 라벨 변환과 제약

- 각 컬러 마스크에서 해당 도로 색과 정확히 같은 픽셀만 선택했습니다. 원본 PNG 이미지를 수정하지 않았습니다.
- OpenCV의 외곽 윤곽선을 YOLO segmentation의 `class_id x1 y1 ...` 다각형 줄로 변환했습니다. 좌표는 원본 이미지 너비·높이로 나눈 0~1 범위입니다.
- 외곽 윤곽선 면적이 원본 프레임의 0.1% 미만인 작은 조각은 잡음으로 보고 제외했습니다. 기준 이상인 분리 영역은 각각 다각형으로 저장했습니다.
- YOLO 다각형에는 구멍을 표시하는 방법이 없습니다. 따라서 도로 영역 안의 구멍·무효 픽셀은 다각형 변환에서 채워질 수 있습니다. 픽셀 단위 원본 정답이 필요하면 원본 컬러 마스크를 사용하세요.
- `images/`의 이미지는 원본에 대한 하드링크를 우선 만들고, 하드링크가 안 되는 파일시스템에서는 상대 심볼릭 링크를 사용합니다. 이 경로의 이미지를 편집하면 원본에도 영향을 줄 수 있습니다.
- `samples/overlays/`에는 도로 폴리곤이 있는 각 출처의 train/val에서 첫 예시를 최대 한 장씩 저장했습니다. 초록색은 선택된 도로 영역, 노란색은 추출한 윤곽선입니다.

## 실행 및 결과 크기

저장소 루트에서 `.venv-yolo/bin/python ros2_ws/src/team_07/tools/prepare_road_dataset.py`를 실행하면 같은 산출물을 다시 준비합니다. `data.yaml`의 `path`에는 이 산출물의 절대 경로를 기록합니다. 스크립트의 경로·분할·색·면적 기준은 파일 안의 상수로 관리합니다.

이번 실행에서 생성된 YOLO 텍스트 라벨은 {total_labels_bytes:,} bytes, overlay 예시는 {overlays_bytes:,} bytes입니다. 원본 이미지는 중복 복사하지 않았습니다.
"""
    (OUTPUT / "README.md").write_text(readme, encoding="utf-8")


def main():
    rows = source_rows()
    for split in ("train", "val"):
        (OUTPUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT / "labels" / split).mkdir(parents=True, exist_ok=True)
    overlay_dir = OUTPUT / "samples" / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)

    colors = {"camvid": camvid_road_bgr(), "kitti": tuple(reversed(KITTI_ROAD_RGB))}
    stats = defaultdict(lambda: defaultdict(lambda: {"images": 0, "positive": 0, "polygons": 0, "label_bytes": 0}))
    overlay_splits = defaultdict(set)
    overlay_sizes = []

    for source, image, mask_path, group, _frame, output_name in rows:
        split = split_for(source, group)
        mask_image = cv2.imread(str(mask_path), cv2.IMREAD_COLOR)
        if mask_image is None:
            raise ValueError(f"Could not read mask: {mask_path}")
        binary, polygons = road_contours(mask_image, colors[source])
        height, width = binary.shape
        image_check = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if image_check is None or image_check.shape[:2] != (height, width):
            raise ValueError(f"Image and mask dimensions differ: {image} / {mask_path}")
        image_destination = OUTPUT / "images" / split / output_name
        ensure_image_link(image, image_destination)
        text = label_text(polygons, width, height)
        label_destination = OUTPUT / "labels" / split / f"{Path(output_name).stem}.txt"
        label_destination.write_text(text, encoding="utf-8")

        part = stats[source][split]
        part["images"] += 1
        part["positive"] += bool(polygons)
        part["polygons"] += len(polygons)
        part["label_bytes"] += len(text.encode("utf-8"))

        if polygons and split not in overlay_splits[source]:
            overlay_path = overlay_dir / f"{source}_{split}_{Path(output_name).stem}.jpg"
            write_overlay(image, polygons, overlay_path)
            overlay_sizes.append(overlay_path.stat().st_size)
            overlay_splits[source].add(split)

    if CAMVID_VAL_SEQUENCE not in {row[3] for row in rows if row[0] == "camvid"}:
        raise ValueError(f"CamVid validation sequence not found: {CAMVID_VAL_SEQUENCE}")
    if KITTI_VAL_PREFIX not in {row[3] for row in rows if row[0] == "kitti"}:
        raise ValueError(f"KITTI validation prefix not found: {KITTI_VAL_PREFIX}")

    overlay_bytes = sum(overlay_sizes)
    write_dataset_files(stats, overlay_bytes)
    for source in ("camvid", "kitti"):
        for split in ("train", "val"):
            part = stats[source][split]
            print(
                f"{source} {split}: images={part['images']} masks={part['images']} "
                f"positive={part['positive']} polygons={part['polygons']}"
            )
    label_bytes = sum(part["label_bytes"] for source in stats.values() for part in source.values())
    print(f"outputs: {OUTPUT}")
    print(f"YOLO label bytes={label_bytes} overlay bytes={overlay_bytes}")


if __name__ == "__main__":
    main()
