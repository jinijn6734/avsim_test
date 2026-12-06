from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import yaml

from event_detection_settings import SIGNAL_COLOR_CLASSES, SIGNAL_COLOR_DATA_FOLDER


PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE))

from team_07.image_preprocessing import read_bgr


COLOR_BY_ID = {
    class_id: name.removeprefix("traffic_light_")
    for class_id, name in enumerate(SIGNAL_COLOR_CLASSES)
    if name.startswith("traffic_light_")
}
COLORS = tuple(COLOR_BY_ID.values())
PREDICTIONS = (*COLORS, "unknown")
CSV_FIELDS = ("split", "stem", "source", "image", "label_line", "actual", "predicted", "horizontal",
              "x1", "y1", "x2", "y2")


def load_classifier(path):
    spec = importlib.util.spec_from_file_location("team_07._evaluated_signal_color", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"색 판독 Python 파일이 필요합니다 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.classify_signal_color


def read_boxes(label):
    for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        actual = COLOR_BY_ID.get(int(fields[0]))
        if actual is None:
            continue
        cx, cy, width, height = map(float, fields[1:])
        if not all(map(math.isfinite, (cx, cy, width, height))) or min(width, height) <= 0:
            raise ValueError(f"신호등 상자 좌표 오류 {label} {line_number}행")
        yield line_number, actual, cx, cy, width, height


def evaluate(args, classify):
    manifest = args.dataset / ("balanced_color_evaluation.csv" if args.balanced else "manifest.csv")
    image_root = args.image_root or args.dataset
    all_boxes = Counter()
    horizontal_boxes = Counter()
    rows = []
    image_count = 0
    with manifest.open(encoding="utf-8", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["split"] != args.split or (args.source and record["source"] != args.source):
                continue
            label = args.dataset / record["label"]
            boxes = list(read_boxes(label))
            if not boxes:
                continue
            image = read_bgr(image_root / record["image"])
            image_height, image_width = image.shape[:2]
            image_count += 1
            for line_number, actual, cx, cy, width, height in boxes:
                box = (
                    max(0, math.floor((cx - width / 2) * image_width)),
                    max(0, math.floor((cy - height / 2) * image_height)),
                    min(image_width, math.ceil((cx + width / 2) * image_width)),
                    min(image_height, math.ceil((cy + height / 2) * image_height)),
                )
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f"영상 내에 신호등 상자가 없습니다 {label} {line_number}행")
                predicted = classify(image, box)
                if predicted not in PREDICTIONS:
                    raise ValueError(f"지원하지 않는 색 판독값 {predicted!r}")
                horizontal = width * image_width >= 1.5 * height * image_height
                all_boxes[actual, predicted] += 1
                if horizontal:
                    horizontal_boxes[actual, predicted] += 1
                if args.csv:
                    rows.append((args.split, record["stem"], record["source"], record["image"],
                                 line_number, actual, predicted, int(horizontal), *box))
    if not image_count:
        raise ValueError(f"선택한 범위에 신호 색 라벨이 없습니다 {manifest}")
    return image_count, all_boxes, horizontal_boxes, rows


def print_matrix(title, matrix):
    total = sum(matrix.values())
    correct = sum(matrix[color, color] for color in COLORS)
    unknown = sum(matrix[color, "unknown"] for color in COLORS)
    false_green = sum(matrix[color, "green"] for color in ("red", "yellow"))
    stop_count = sum(matrix[color, prediction] for color in ("red", "yellow") for prediction in PREDICTIONS)
    print(f"\n{title} {total:,}개 | 정답 {correct:,}개 | 미확정 {unknown:,}개 | "
          f"빨강·노랑 → 초록 {false_green:,}/{stop_count:,}")
    print(f"{'정답':>9}" + "".join(f"{color:>9}" for color in PREDICTIONS))
    for actual in COLORS:
        print(f"{actual:>9}" + "".join(f"{matrix[actual, predicted]:>9,}" for predicted in PREDICTIONS))


def main():
    parser = argparse.ArgumentParser(description="정답 신호등 상자에서 OpenCV 점등색을 평가합니다")
    parser.add_argument("--split", required=True, choices=("train", "val", "test"), help="평가할 분할")
    parser.add_argument("--dataset", type=Path, default=ROOT / SIGNAL_COLOR_DATA_FOLDER,
                        help="9클래스 신호색 데이터 폴더")
    parser.add_argument("--image-root", type=Path,
                        help="이미지만 읽을 기존 데이터 폴더 (images/train, images/val, images/test 포함)")
    parser.add_argument("--classifier", type=Path, default=PACKAGE / "team_07/signal_color_candidate.py",
                        help="classify_signal_color를 제공하는 Python 파일")
    parser.add_argument("--balanced", action="store_true", help="기존 색 균형 진단 목록 사용")
    parser.add_argument("--source", help="manifest의 source 한 종류만 평가")
    parser.add_argument("--csv", type=Path, help="상자별 결과를 저장할 새 CSV 파일")
    args = parser.parse_args()
    if args.balanced and args.split == "train":
        parser.error("색 균형 진단 목록에는 val과 test만 있습니다")
    with (args.dataset / "data.yaml").open(encoding="utf-8") as stream:
        names = yaml.safe_load(stream)["names"]
    if names not in (dict(enumerate(SIGNAL_COLOR_CLASSES)), list(SIGNAL_COLOR_CLASSES)):
        parser.error("9클래스 신호색 데이터의 클래스 순서가 필요합니다")

    cv2.setNumThreads(1)
    image_count, all_boxes, horizontal_boxes, rows = evaluate(args, load_classifier(args.classifier))
    if args.csv:
        with args.csv.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(CSV_FIELDS)
            writer.writerows(rows)
    mode = "색 균형 목록" if args.balanced else "전체 목록"
    print(f"{args.split} {mode} | {args.source or '모든 출처'} | 색 라벨 영상 {image_count:,}장")
    print_matrix("전체 상자", all_boxes)
    print_matrix("가로형 상자 (폭 ≥ 높이 × 1.5)", horizontal_boxes)


if __name__ == "__main__":
    main()
