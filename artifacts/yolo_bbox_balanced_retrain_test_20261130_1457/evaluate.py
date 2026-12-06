import csv
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

os.environ["YOLO_CONFIG_DIR"] = "/tmp/avsim-balanced-detection-test-config"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/avsim-balanced-detection-test-mpl"

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import SETTINGS
from ultralytics.utils.metrics import DetMetrics
from ultralytics.utils.ops import xywh2xyxy

OUTPUT = Path(__file__).resolve().parent
WEIGHTS = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/training_results/yolo26s-FT-v1-bbox-balanced-622-20261130-110610-_dv13eei/weights/best.pt")
DATA = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15")
NAMES = dict(enumerate(("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")))
BATCH = 4
CONFIDENCE = 0.25


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def emit(message):
    print(message, flush=True)
    with (OUTPUT / "evaluation.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def counts(ground, predictions, matched):
    targets = np.bincount(ground[:, 0].astype(int), minlength=5)
    predicted = np.bincount(predictions[:, 5].astype(int), minlength=5)
    tp = np.bincount(predictions[matched[:, 0], 5].astype(int), minlength=5)
    return np.stack((targets, predicted, tp, predicted - tp, targets - tp), axis=1)


def draw_panel(image, boxes, truth):
    panel = image.copy()
    for row in boxes:
        if truth:
            class_id, x1, y1, x2, y2 = row
            label = NAMES[int(class_id)]
        else:
            x1, y1, x2, y2, confidence, class_id = row
            label = f"{NAMES[int(class_id)]} {confidence:.2f}"
        p1, p2 = (round(x1), round(y1)), (round(x2), round(y2))
        color = (60, 220, 60) if truth else (0, 180, 255)
        cv2.rectangle(panel, p1, p2, color, 1)
        cv2.putText(panel, label, (p1[0], max(12, p1[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1, cv2.LINE_AA)
    return panel


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU에 접근할 수 없습니다")
    dict.update(SETTINGS, {"sync": False, "wandb": False, "mlflow": False, "comet": False, "clearml": False})
    with (DATA / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = sorted((row for row in csv.DictReader(stream) if row["split"] == "test"), key=lambda row: row["stem"])
    if len(rows) != 3150:
        raise ValueError(f"시험 이미지 수가 예상과 다릅니다: {len(rows)}")
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    model = YOLO(str(WEIGHTS), task="detect")
    if model.names != NAMES:
        raise ValueError(f"모델 클래스가 다릅니다: {model.names}")
    checkpoint = model.ckpt or {}
    with (WEIGHTS.parents[1] / 'results.csv').open(encoding='utf-8', newline='') as stream:
        training_rows = [{key.strip(): value.strip() for key, value in row.items()} for row in csv.DictReader(stream)]
    best_row = max(training_rows, key=lambda row: float(row['metrics/mAP50-95(B)']))
    emit(f"weights={WEIGHTS}; checkpoint_epoch_raw={checkpoint.get('epoch')}; checkpoint_date={checkpoint.get('date')}; selected_epoch_from_training_csv={best_row['epoch']}; completed_epochs={training_rows[-1]['epoch']}")
    emit(f"data={DATA}; split=test; images={len(rows)}; sources={dict(Counter(row['source'] for row in rows))}")
    emit(f"ultralytics={ultralytics.__version__}; torch={torch.__version__}; gpu={torch.cuda.get_device_name(0)}")
    emit(f"imgsz=640; batch={BATCH}; FP16; AP confidence floor=0.001; fixed confidence>={CONFIDENCE}; IoU=0.50; augment=False")
    validator = DetectionValidator(save_dir=OUTPUT, args={"plots": False, "save_json": False, "save_txt": False})
    metrics = {scope: DetMetrics(names=NAMES) for scope in ("all", "avsim", "public")}
    totals = {scope: np.zeros((5, 5), dtype=np.int64) for scope in metrics}
    image_counts = Counter()
    image_rows, prediction_rows, examples = [], [], {}
    inference_ms = []
    started = perf_counter()
    for offset in range(0, len(rows), BATCH):
        chunk = rows[offset:offset + BATCH]
        frames = [cv2.imread(str(DATA / row["image"]), cv2.IMREAD_COLOR) for row in chunk]
        for frame, row in zip(frames, chunk):
            if frame is None or frame.shape != (640, 640, 3):
                raise ValueError(f"전처리 이미지 형식이 다릅니다: {row['image']}")
        results = model.predict(frames, device=0, imgsz=640, rect=False, quantize=16, conf=0.001, iou=0.7, max_det=300, augment=False, compile=False, save=False, verbose=False)
        if offset == 0:
            parameter = next(model.predictor.model.model.parameters())
            emit(f"inference_device={parameter.device}; inference_dtype={parameter.dtype}; output_device={results[0].boxes.data.device}")
        for row, result in zip(chunk, results):
            label_rows = [list(map(float, line.split())) for line in (DATA / row["label"]).read_text().splitlines() if line.strip()]
            labels = torch.tensor(label_rows, dtype=torch.float32).reshape(-1, 5)
            target = {"cls": labels[:, 0], "bboxes": xywh2xyxy(labels[:, 1:]) * 640}
            boxes = result.boxes.data.detach().cpu()
            boxes = boxes[torch.argsort(boxes[:, 4], descending=True)]
            pred = {"bboxes": boxes[:, :4], "cls": boxes[:, 5]}
            matches = validator._process_batch(pred, target)["tp"]
            fixed_boxes = boxes[boxes[:, 4] >= CONFIDENCE]
            fixed_pred = {"bboxes": fixed_boxes[:, :4], "cls": fixed_boxes[:, 5]}
            fixed_matches = validator._process_batch(fixed_pred, target)["tp"]
            ground = torch.cat((target["cls"][:, None], target["bboxes"]), dim=1).numpy()
            fixed = fixed_boxes.numpy()
            count = counts(ground, fixed, fixed_matches)
            stat = {"tp": matches, "conf": boxes[:, 4].numpy(), "pred_cls": boxes[:, 5].numpy(), "target_cls": target["cls"].numpy(), "target_img": np.unique(target["cls"].numpy()), "im_name": row["stem"]}
            domain = "avsim" if row["source"] == "avsim_camera" else "public"
            for scope in ("all", domain):
                metrics[scope].update_stats(stat)
                totals[scope] += count
                image_counts[scope] += 1
            for class_id, name in NAMES.items():
                gt, predicted, tp, fp, fn = map(int, count[class_id])
                image_rows.append({"image": row["image"], "source": row["source"], "class": name, "ground_truth": gt, "predictions": predicted, "tp": tp, "fp": fp, "fn": fn})
                if gt + predicted == 0:
                    continue
                for kind, score, include in (("detected", (tp, -fn, -fp), tp > 0), ("errors", (fn + fp, fn, fp), fn + fp > 0)):
                    key = (class_id, kind)
                    ranking = (domain == "avsim", *score)
                    if include and (key not in examples or ranking > examples[key][0]):
                        examples[key] = (ranking, row, ground.copy(), fixed.copy(), count[class_id].copy())
            for prediction, correct in zip(fixed, fixed_matches[:, 0]):
                x1, y1, x2, y2, confidence, class_id = prediction
                prediction_rows.append({"image": row["image"], "source": row["source"], "class": NAMES[int(class_id)], "confidence": float(confidence), "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2), "matched_iou50": int(correct)})
            inference_ms.append(result.speed["inference"])
        completed = offset + len(chunk)
        if completed % 200 == 0 or completed == len(rows):
            emit(f"progress={completed}/{len(rows)}; elapsed={perf_counter() - started:.1f}s")
    summary_rows = []
    for scope, metric in metrics.items():
        metric.process(plot=False)
        ap = {int(class_id): (float(metric.box.ap50[i]), float(metric.box.ap[i])) for i, class_id in enumerate(metric.box.ap_class_index)}
        for class_id in (*NAMES, -1):
            values = totals[scope].sum(axis=0) if class_id == -1 else totals[scope][class_id]
            gt, predicted, tp, fp, fn = map(int, values)
            precision = tp / predicted if predicted else 0.0
            recall = tp / gt if gt else 0.0
            ap50, ap95 = (metric.box.map50, metric.box.map) if class_id == -1 else ap.get(class_id, (None, None))
            summary = {"scope": scope, "class": "all" if class_id == -1 else NAMES[class_id], "images": image_counts[scope], "ground_truth": gt, "predictions": predicted, "tp": tp, "fp": fp, "fn": fn, "precision_conf025": precision, "recall_conf025": recall, "f1_conf025": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "AP50": ap50, "AP50_95": ap95}
            summary_rows.append(summary)
            emit(" | ".join(f"{key}={value:.6f}" if isinstance(value, float) else f"{key}={value}" for key, value in summary.items()))
    write_csv(OUTPUT / "metrics.csv", summary_rows)
    write_csv(OUTPUT / "images.csv", image_rows)
    write_csv(OUTPUT / "predictions_conf025.csv", prediction_rows)
    examples_dir = OUTPUT / "examples"
    examples_dir.mkdir(exist_ok=True)
    example_rows = []
    thumbnails = []
    for (class_id, kind), (_, row, ground, predictions, count) in sorted(examples.items()):
        image = cv2.imread(str(DATA / row["image"]))
        canvas = np.full((680, 1280, 3), 245, dtype=np.uint8)
        canvas[40:, :640] = draw_panel(image, ground, True)
        canvas[40:, 640:] = draw_panel(image, predictions, False)
        title = f"{NAMES[class_id]} / {kind} | GT green (left) / YOLO conf>=0.25 orange (right)"
        cv2.putText(canvas, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        cv2.putText(canvas, row["stem"][:150], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1, cv2.LINE_AA)
        name = f"{class_id}_{NAMES[class_id]}_{kind}.jpg"
        cv2.imwrite(str(examples_dir / name), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93])
        thumbnails.append(cv2.resize(canvas, (640, 340)))
        example_rows.append({"example": f"examples/{name}", "image": row["image"], "source": row["source"], "class": NAMES[class_id], "kind": kind, "ground_truth": int(count[0]), "predictions": int(count[1]), "tp": int(count[2]), "fp": int(count[3]), "fn": int(count[4])})
    write_csv(OUTPUT / "examples.csv", example_rows)
    sheet = np.full((((len(thumbnails) + 1) // 2) * 340, 1280, 3), 245, dtype=np.uint8)
    for index, thumbnail in enumerate(thumbnails):
        y, x = (index // 2) * 340, (index % 2) * 640
        sheet[y:y + 340, x:x + 640] = thumbnail
    cv2.imwrite(str(OUTPUT / "overview.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94])
    emit(f"inference_mean_ms_per_image={np.mean(inference_ms):.3f}; torch_peak_allocated_MiB={torch.cuda.max_memory_allocated(0) / 2**20:.1f}; torch_peak_reserved_MiB={torch.cuda.max_memory_reserved(0) / 2**20:.1f}; wall_seconds={perf_counter() - started:.1f}")
    emit(f"output={OUTPUT}")


if __name__ == "__main__":
    main()
