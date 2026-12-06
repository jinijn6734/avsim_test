import argparse
import csv
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import cv2


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PACKAGE = ROOT / "ros2_ws/src/team_07"
sys.path.insert(0, str(PACKAGE / "tools"))

from evaluate_signal_color import PREDICTIONS, load_classifier, read_bgr


def cases():
    holdout = HERE.parent / "new_holdout"
    selections = (
        (None, HERE / "cast_boxes.csv", "truth"),
        ("bosch_intervals", holdout / "bosch_interval_scores.csv", "visual_reference"),
        ("bdd_clips", holdout / "bdd_clip_scores.csv", "state"),
        ("s2_intervals", holdout / "s2_intervals_scores.csv", "state"),
        ("a2d2_visual", holdout / "a2d2_visual_scores.csv", "state"),
        ("bosch_amber", holdout / "bosch_amber_scores.csv", "state"),
        ("bdd_remaining", holdout / "bdd_remaining_scores.csv", "state"),
        ("bosch_remaining", holdout / "bosch_remaining_scores.csv", "visual_reference"),
        ("bosch_off", holdout / "bosch_off_scores.csv", "state"),
        ("native_full", HERE / "native_full_scores.csv", "truth"),
        (None, holdout / "autoware_scores.csv", "state"),
        ("lisa_spaced", holdout / "lisa_scores.csv", "state"),
    )
    for cohort, path, truth_field in selections:
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                box = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
                if "horizontal" in row:
                    horizontal = row["horizontal"] == "1"
                else:
                    horizontal = box[2] - box[0] >= 1.5 * (box[3] - box[1])
                yield cohort or row["cohort"], row["source_image"], box, row[truth_field], horizontal, row["cast"]


def main():
    parser = argparse.ArgumentParser(description="원본 및 전처리 상자를 CPU에서 순서대로 대조합니다")
    parser.add_argument("--classifier", type=Path, default=PACKAGE / "team_07/signal_color_candidate.py")
    parser.add_argument("--changes", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    classify = load_classifier(args.classifier)
    totals = Counter()
    previous_path = None
    with ExitStack() as files:
        changes = None
        if args.changes:
            changes = csv.writer(files.enter_context(args.changes.open("x", encoding="utf-8", newline="")))
            changes.writerow(("cohort", "source_image", "x1", "y1", "x2", "y2", "truth", "cast", "candidate"))
        summary = csv.writer(files.enter_context(args.summary.open("x", encoding="utf-8", newline=""))
                             if args.summary else sys.stdout)
        for group, path, box, truth, horizontal, before in cases():
            if path != previous_path:
                image = read_bgr(ROOT / path)
                previous_path = path
            after = classify(image, box)
            totals[group, "all", truth, after] += 1
            if horizontal:
                totals[group, "horizontal", truth, after] += 1
            if changes and before != after:
                changes.writerow((group, path, *box, truth, before, after))
        summary.writerow(("cohort", "orientation", "truth", *PREDICTIONS))
        for group, orientation, truth in sorted({key[:3] for key in totals}):
            summary.writerow((group, orientation, truth, *(totals[group, orientation, truth, p] for p in PREDICTIONS)))


if __name__ == "__main__":
    main()
