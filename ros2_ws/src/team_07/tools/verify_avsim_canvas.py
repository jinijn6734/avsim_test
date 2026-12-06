from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from augment_school_zone_dataset import ROOT, read_bgr, read_rows, write_rows
from export_avsim_canvas_labels import AUDITS, REVIEWS, canvas_boxes, indexed_rows
from preprocess_avsim_review_images import PREPARED


def verify(dataset=PREPARED, reviews=REVIEWS, audits=AUDITS):
    rows = read_rows(dataset / "frames.csv")
    frames = {(r["seed"], r["file"]): r for r in rows}
    first = indexed_rows(reviews, frames)
    final = indexed_rows(audits, frames)
    if len(frames) != len(rows) or frames.keys() != first.keys() or frames.keys() != final.keys():
        raise ValueError(f"전체 {len(rows)}, 고유 원본 {len(frames)}, 1차 {len(first)}, 독립 검토 {len(final)}")
    counts = Counter()
    max_error = 0.0
    expected = set()
    stats = []
    for key, frame in frames.items():
        path = dataset / frame["image"]
        canvas = read_bgr(path)
        raw = read_bgr(ROOT / frame["original"])
        if (canvas.shape != (640, 640, 3) or raw.shape != (480, 640, 3)
                or not np.array_equal(canvas[80:560], raw)
                or not np.all(canvas[:80] == 114) or not np.all(canvas[560:] == 114)):
            raise ValueError(f"전처리 캔버스와 원본의 픽셀이 다릅니다 {key}")
        row = final[key]
        if row["draft_boxes_640"] != first[key]["boxes_640"]:
            raise ValueError(f"재검토가 완료된 1차 좌표와 다릅니다 {key}")
        boxes = canvas_boxes(row, frame)
        label = dataset / "labels" / key[0] / Path(key[1]).with_suffix(".txt")
        expected.add(label)
        text = label.read_text(encoding="utf-8").splitlines()
        if len(text) != len(boxes):
            raise ValueError(f"수동 상자 수와 YOLO 행 수가 다릅니다 {key}")
        split = frame["split"]
        counts[split, "frames"] += 1
        counts[split, "empty"] += not boxes
        counts[split, "start"] += int(row["start"])
        counts[split, "end"] += int(row["end"])
        for line, (cls, x1, y1, x2, y2) in zip(text, boxes):
            label_class, *numbers = line.split()
            cx, cy, width, height = (float(n) * 640 for n in numbers)
            reconstructed = (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)
            error = max(abs(a - b) for a, b in zip(reconstructed, (x1, y1, x2, y2)))
            if int(label_class) != cls or not np.isfinite(reconstructed).all() or error > 0.00001:
                raise ValueError(f"검출 클래스 또는 학습 픽셀 복원 오차 {key} {line}")
            max_error = max(max_error, error)
            counts[split, cls] += 1
    if set((dataset / "labels").glob("*/*.txt")) != expected:
        raise ValueError("원본과 일치하지 않는 최종 라벨 경로가 있습니다.")
    for split in ("train", "val", "test"):
        stats.append(dict(split=split, frames=counts[split, "frames"], verified_empty=counts[split, "empty"],
                          person=counts[split, 0], car=counts[split, 1], traffic_cone=counts[split, 2],
                          traffic_light=counts[split, 3], school_zone_sign=counts[split, 4],
                          entrance_signs=counts[split, "start"], exit_signs=counts[split, "end"]))
    write_rows(dataset / "verified_class_counts.csv", stats)
    print(f"독립 검토 {len(final)}장, YOLO 좌표 최대 픽셀 복원 오차 {max_error:.8f}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    verify()
