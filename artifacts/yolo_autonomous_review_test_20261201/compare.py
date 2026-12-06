import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


OUTPUT = Path(__file__).resolve().parent
PREVIOUS = OUTPUT.parent / "yolo_all_weights_comparison_20261130"
DATA = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15")
NAMES = ("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")
VERSIONS = ("m036", "m035", "m001", "m028", "new_best", "new_last")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw(image, boxes, truth=False):
    panel = image.copy()
    color = (40, 220, 40) if truth else (0, 180, 255)
    for box in boxes:
        if truth:
            cls, x1, y1, x2, y2 = box
            label = NAMES[int(cls)]
        else:
            x1, y1, x2, y2, confidence, cls = box
            label = f"{NAMES[int(cls)]} {confidence:.2f}"
        cv2.rectangle(panel, (round(x1), round(y1)), (round(x2), round(y2)), color, 1)
        cv2.putText(panel, label, (round(x1), max(12, round(y1) - 3)), 0, .32, color, 1, cv2.LINE_AA)
    return panel


def main():
    old = read_csv(PREVIOUS / "metrics.csv")
    new = read_csv(OUTPUT / "metrics.csv")
    all_rows = [row for row in old + new if row["model_id"] in VERSIONS]
    index = {(row["model_id"], row["scope"], row["class"]): row for row in all_rows}
    comparison = []
    for version in VERSIONS:
        for scope in ("all", "avsim", "public"):
            for mode, classes in (("4class", NAMES[:4]), ("5class", NAMES)):
                combined = dict(index[version, scope, "common4" if mode == "4class" else "all"])
                combined["mode"] = mode
                parts = [index[version, scope, name] for name in classes]
                available = [row for row in parts if int(row["ground_truth"]) > 0]
                combined["macro_f1_conf025"] = sum(float(row["f1_conf025"]) for row in available) / len(available)
                comparison.append(combined)
    write_csv(OUTPUT / "comparison.csv", comparison)
    write_csv(OUTPUT / "class_comparison.csv", [row for row in all_rows if row["class"] in NAMES])
    metrics = ("AP50", "AP50_95", "precision_conf025", "recall_conf025", "f1_conf025", "macro_f1_conf025")
    deltas = []
    for row in comparison:
        if row["model_id"] not in ("new_best", "new_last"):
            continue
        for baseline in ("m036", "m035", "m001", "m028"):
            before = next(part for part in comparison if (part["model_id"], part["scope"], part["mode"]) == (baseline, row["scope"], row["mode"]))
            for metric in metrics:
                deltas.append(dict(model_id=row["model_id"], baseline=baseline, scope=row["scope"], mode=row["mode"],
                                   metric=metric, before=before[metric], after=row[metric],
                                   delta_percentage_points=100 * (float(row[metric]) - float(before[metric]))))
    write_csv(OUTPUT / "deltas.csv", deltas)
    for row in comparison:
        if row["scope"] == "all":
            print(row["model_id"], row["mode"], "AP50", row["AP50"], "AP95", row["AP50_95"],
                  "P", row["precision_conf025"], "R", row["recall_conf025"], "F1", row["f1_conf025"], "macroF1", row["macro_f1_conf025"])
    manifest = {row["image"]: row for row in read_csv(DATA / "manifest.csv") if row["split"] == "test"}
    before_folder = OUTPUT.parent / "yolo_bbox_balanced_test_20261130"
    before = {(row["image"], row["class"]): row for row in read_csv(before_folder / "images.csv")}
    after = read_csv(OUTPUT / "new_best/images.csv")
    choices = []
    seen = set()
    for cls in ("person", "traffic_light", "school_zone_sign"):
        candidates = [row for row in after if row["source"] == "avsim_camera" and row["class"] == cls and int(row["ground_truth"]) > 0]
        key = lambda row: (int(row["tp"]) - int(before[row["image"], cls]["tp"]), int(row["ground_truth"]))
        for role, ordered in (("max_delta", sorted(candidates, key=key, reverse=True)), ("min_delta", sorted(candidates, key=key))):
            row = next(item for item in ordered if item["image"] not in seen)
            seen.add(row["image"])
            choices.append(dict(image=row["image"], focus_class=cls, selection=role,
                                previous_tp=before[row["image"], cls]["tp"], latest_tp=row["tp"],
                                delta_tp=int(row["tp"]) - int(before[row["image"], cls]["tp"]), ground_truth=row["ground_truth"]))
    predictions = {}
    for version, folder in (("previous", before_folder), ("new_best", OUTPUT / "new_best")):
        grouped = defaultdict(list)
        for row in read_csv(folder / "predictions_conf025.csv"):
            if row["image"] in seen:
                grouped[row["image"]].append([float(row[key]) for key in ("x1", "y1", "x2", "y2", "confidence")] + [NAMES.index(row["class"])])
        predictions[version] = grouped
    (OUTPUT / "examples").mkdir(exist_ok=True)
    for ordinal, selected in enumerate(choices, 1):
        row = manifest[selected["image"]]
        image = cv2.imread(str(DATA / row["image"]))
        labels = np.asarray([list(map(float, line.split())) for line in (DATA / row["label"]).read_text().splitlines() if line.strip()]).reshape(-1, 5)
        ground = labels.copy()
        ground[:, 1:3] = (labels[:, 1:3] - labels[:, 3:5] / 2) * 640
        ground[:, 3:5] = (labels[:, 1:3] + labels[:, 3:5] / 2) * 640
        panels = [draw(image, ground, True), draw(image, predictions["previous"][row["image"]]), draw(image, predictions["new_best"][row["image"]])]
        canvas = np.zeros((680, 1920, 3), dtype=np.uint8)
        for number, (title, panel) in enumerate(zip(("Ground truth", "Initial model m036", "New best"), panels)):
            canvas[40:, number * 640:(number + 1) * 640] = panel
            cv2.putText(canvas, title, (number * 640 + 8, 27), 0, .65, (255, 255, 255), 1, cv2.LINE_AA)
        filename = f"examples/{ordinal:02}_{selected['focus_class']}.jpg"
        cv2.imwrite(str(OUTPUT / filename), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
        selected["comparison_image"] = filename
    write_csv(OUTPUT / "examples.csv", choices)


if __name__ == "__main__":
    main()
