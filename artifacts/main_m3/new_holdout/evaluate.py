import argparse
import csv
import math
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = ROOT / "ros2_ws/src/team_07"
sys.path.insert(0, str(PACKAGE / "tools"))

from evaluate_signal_color import PREDICTIONS, load_classifier, read_bgr


def evaluate(selection, baseline, candidate):
    with selection.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for source, group in groupby(reader, key=lambda row: row["source_image"]):
            rows = list(group)
            image_path = HERE / "bosch_rgb" / source if rows[0]["archive"] else ROOT / source
            image = read_bgr(image_path)
            height, width = image.shape[:2]
            for row in rows:
                if (width, height) != (int(row["image_width"]), int(row["image_height"])):
                    raise ValueError(f"원본 영상 해상도 불일치 {image_path}")
                x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"원본 상자 좌표 오류 {image_path}")
                box = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
                actual = row["state"]
                expected = "unknown" if actual == "off" else actual
                before = baseline(image, box)
                after = candidate(image, box)
                if before not in PREDICTIONS or after not in PREDICTIONS:
                    raise ValueError(f"지원하지 않는 색 판독값 {before!r}, {after!r}")
                yield dict(row, expected=expected, baseline=before, candidate=after)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        cohort = row["cohort"]
        groups[("all", "all", "all")].append(row)
        for group in ("all", cohort):
            if group != "all":
                groups[(group, "all", "all")].append(row)
            groups[(group, "state", row["state"])].append(row)
        for aspect in ("size", "orientation", "timeofday"):
            if row[aspect]:
                groups[(cohort, aspect, row[aspect])].append(row)

    for (cohort, dimension, subset), group in sorted(groups.items()):
        stats = dict(
            cohort=cohort, dimension=dimension, subset=subset,
            frames=len({row["stem"] for row in group}), boxes=len(group),
        )
        for method in ("baseline", "candidate"):
            stats[f"{method}_correct"] = sum(row[method] == row["expected"] for row in group)
            for output in PREDICTIONS:
                stats[f"{method}_{output}"] = sum(row[method] == output for row in group)
            stats[f"{method}_stop_as_green"] = sum(
                row["state"] in ("red", "yellow") and row[method] == "green" for row in group
            )
            stats[f"{method}_off_as_lit"] = sum(
                row["state"] == "off" and row[method] != "unknown" for row in group
            )
        stats["candidate_only_correct"] = sum(
            row["candidate"] == row["expected"] != row["baseline"] for row in group
        )
        stats["baseline_only_correct"] = sum(
            row["baseline"] == row["expected"] != row["candidate"] for row in group
        )
        yield stats


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="원본 신호등 상자에서 OpenCV 판독기를 비교합니다")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=HERE / "selection.csv")
    parser.add_argument("--output-prefix", type=Path, default=HERE / "comparison")
    args = parser.parse_args()

    cv2.setNumThreads(1)
    rows = list(evaluate(args.selection, load_classifier(args.baseline), load_classifier(args.candidate)))
    if not rows:
        raise ValueError(f"평가할 원본 상자가 없습니다 {args.selection}")
    summary = list(summarize(rows))
    write_csv(args.output_prefix.with_name(f"{args.output_prefix.name}_boxes.csv"), rows)
    write_csv(args.output_prefix.with_name(f"{args.output_prefix.name}_summary.csv"), summary)
    for item in summary:
        if item["dimension"] == "all":
            print(f'{item["cohort"]} | {item["frames"]}장, {item["boxes"]}상자 | '
                  f'원본 {item["baseline_correct"]}개, 후보 {item["candidate_correct"]}개 정답 | '
                  f'빨강·황색 → 초록 {item["baseline_stop_as_green"]} → {item["candidate_stop_as_green"]} | '
                  f'꺼짐 → 점등 {item["baseline_off_as_lit"]} → {item["candidate_off_as_lit"]}')


if __name__ == "__main__":
    main()
