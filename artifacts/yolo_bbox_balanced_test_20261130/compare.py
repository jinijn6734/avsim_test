import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
BASELINE = OUTPUT.parent / "yolo_detection_test_20261130_0014"
DATA = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15")
NAMES = ("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")
BUCKETS = ("short_lt8", "short_8_to_lt16", "short_ge16")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matched_targets(ground, predictions):
    found = np.zeros(len(ground), dtype=bool)
    if not len(ground) or not len(predictions):
        return found
    g = ground[:, 1:]
    p = predictions[:, :4]
    intersection = np.maximum(np.minimum(g[:, None, 2:], p[None, :, 2:]) - np.maximum(g[:, None, :2], p[None, :, :2]), 0).prod(2)
    area_g = (g[:, 2:] - g[:, :2]).prod(1)
    area_p = (p[:, 2:] - p[:, :2]).prod(1)
    iou = intersection / (area_g[:, None] + area_p[None, :] - intersection + 1e-7)
    iou *= ground[:, 0, None] == predictions[None, :, 5]
    for j in np.flatnonzero((iou >= 0.5).any(0)):
        available = np.where(found, 0, iou[:, j])
        k = available.argmax()
        if available[k] >= 0.5:
            found[k] = True
    return found


def main():
    before = {(r["scope"], r["class"]): r for r in read_csv(BASELINE / "metrics.csv")}
    after = {(r["scope"], r["class"]): r for r in read_csv(OUTPUT / "metrics.csv")}
    comparison = []
    for key, new in after.items():
        old = before[key]
        for metric in ("AP50", "AP50_95", "precision_conf025", "recall_conf025", "f1_conf025"):
            if not new[metric] or not old[metric]:
                continue
            a, b = float(old[metric]), float(new[metric])
            comparison.append({"scope": key[0], "class": key[1], "metric": metric, "baseline": a, "balanced": b, "delta_percentage_points": 100 * (b - a)})
    write_csv(OUTPUT / "comparison.csv", comparison)
    manifest = [r for r in read_csv(DATA / "manifest.csv") if r["split"] == "test" and r["source"] == "avsim_camera"]
    size_rows = []
    for version, folder in (("baseline", BASELINE), ("balanced", OUTPUT)):
        predictions = defaultdict(list)
        for r in read_csv(folder / "predictions_conf025.csv"):
            if r["source"] == "avsim_camera":
                predictions[r["image"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2", "confidence")] + [NAMES.index(r["class"])])
        totals = np.zeros((5, 3, 2), dtype=np.int64)
        for row in manifest:
            labels = np.asarray([list(map(float, line.split())) for line in (DATA / row["label"]).read_text().splitlines() if line.strip()], dtype=np.float32).reshape(-1, 5)
            ground = labels.copy()
            ground[:, 1:3] = (labels[:, 1:3] - labels[:, 3:5] / 2) * 640
            ground[:, 3:5] = (labels[:, 1:3] + labels[:, 3:5] / 2) * 640
            predicted = np.asarray(predictions[row["image"]], dtype=np.float32).reshape(-1, 6)
            found = matched_targets(ground, predicted)
            for label, correct in zip(labels, found):
                short = min(label[3:5]) * 640
                bucket = 0 if short < 8 else 1 if short < 16 else 2
                totals[int(label[0]), bucket] += (1, int(correct))
        expected = before if version == "baseline" else after
        for class_id, name in enumerate(NAMES):
            gt, tp = totals[class_id].sum(axis=0)
            if (gt, tp) != (int(expected["avsim", name]["ground_truth"]), int(expected["avsim", name]["tp"])):
                raise ValueError(f"상자 대응 결과 불일치: {version}, {name}, {gt}, {tp}")
            for bucket, (gt, tp) in zip(BUCKETS, totals[class_id]):
                size_rows.append({"version": version, "scope": "avsim", "class": name, "size_bucket": bucket, "ground_truth": int(gt), "tp": int(tp), "recall": float(tp / gt) if gt else ""})
    write_csv(OUTPUT / "avsim_size_recall.csv", size_rows)
    for scope in ("all", "avsim", "public"):
        for name in (*NAMES, "all"):
            old, new = before[scope, name], after[scope, name]
            print(scope, name, "P", new["precision_conf025"], "R", old["recall_conf025"], "->", new["recall_conf025"], "AP50", old["AP50"], "->", new["AP50"])
    for r in size_rows:
        if r["version"] == "balanced" and r["ground_truth"]:
            print(r)


if __name__ == "__main__":
    main()
