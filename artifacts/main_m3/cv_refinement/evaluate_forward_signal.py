import argparse
import csv
import sys
from itertools import groupby
from pathlib import Path

import cv2


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws/src/team_07"))

from team_07.image_preprocessing import read_bgr
from team_07.road_vision import inspect_road
from team_07.signal_color import classify_signal_color as reference_color
from team_07.signal_state import forward_signal


def score_frames(source, cohort, writer):
    with source.open(encoding="utf-8", newline="") as stream:
        for path, records in groupby(csv.DictReader(stream), key=lambda row: row["source_image"]):
            image = read_bgr(ROOT / path)
            boxes = []
            labels = {}
            for row in records:
                pixels = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                xyxy = tuple(float(row.get("raw_" + key, row[key])) for key in ("x1", "y1", "x2", "y2"))
                truth = row["truth"] if cohort == "native_test" else row["visual_reference"]
                if pixels in labels and labels[pixels] != truth:
                    raise ValueError(f"같은 원본 상자의 색 주석이 다릅니다 {path} {pixels}")
                labels[pixels] = truth
                boxes.append((*xyxy, 1.0, 3))
            state, box = forward_signal(image, boxes, [3], image.shape[1] / 2)
            if cohort == "avsim":
                view = inspect_road(image, detection=(state, box))
                if view.signal != state:
                    raise ValueError(f"주행 영상 처리 중 신호색이 달라졌습니다 {path}")
            if box is None:
                writer.writerow((cohort, path, len(boxes), "", "", "", "", "", "", state))
                continue
            left, top, width, height, _ = box
            selected = left, top, left + width, top + height
            writer.writerow((cohort, path, len(boxes), *selected, labels[selected], reference_color(image, selected), state))


def main():
    parser = argparse.ArgumentParser(description="제작자 상자를 전방 신호 선택 함수에 전달해 프레임별 색을 확인합니다")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cohort", "source_image", "box_count", "x1", "y1", "x2", "y2", "selected_truth", "reference", "state"))
        score_frames(HERE.parent / "avsim_horizontal/visual_reference.csv", "avsim", writer)
        score_frames(HERE / "native_full_scores.csv", "native_test", writer)


if __name__ == "__main__":
    main()
