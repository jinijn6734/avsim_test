import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = ROOT / "ros2_ws/src/team_07"
sys.path.insert(0, str(PACKAGE / "tools"))

from evaluate_signal_color import load_classifier, read_bgr


def main():
    parser = argparse.ArgumentParser(description="직접 판독한 원본 상자의 신호색을 대조합니다")
    parser.add_argument("--selection", type=Path, default=HERE / "visual_reference.csv")
    parser.add_argument("--classifier", type=Path, default=PACKAGE / "team_07/signal_color_candidate.py")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    classify = load_classifier(args.classifier)
    counts = Counter()
    with args.selection.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            frame = read_bgr(ROOT / row["source_image"])
            box = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
            predicted = classify(frame, box)
            counts[row["visual_reference"], predicted] += 1
    print("visual_reference,red,yellow,green,unknown")
    for actual in sorted({actual for actual, _ in counts}):
        print(actual, *(counts[actual, p] for p in ("red", "yellow", "green", "unknown")), sep=",")


if __name__ == "__main__":
    main()
