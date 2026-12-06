import csv
import gc
import os
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

os.environ["YOLO_CONFIG_DIR"] = "/tmp/avsim-balanced-detection-test-config"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/avsim-balanced-detection-test-mpl"

import cv2
import numpy as np
import torch
import torchvision
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils import SETTINGS
from ultralytics.utils.metrics import DetMetrics
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy

OUTPUT = Path(__file__).resolve().parent
DATA = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15")
NAMES = dict(enumerate(("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")))
BATCH = 4
CONFIDENCE = 0.25
CACHED = {
    "/mnt/c/Users/polra/Downloads/yolo26s-FT-v1-history/weights/best.pt": "yolo_detection_test_20261130_0014",
    "/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/training_results/yolo26s-FT-v1-bbox-balanced-622/weights/best.pt": "yolo_bbox_balanced_test_20261130",
    "/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/training_results/yolo26s-FT-v1-bbox-balanced-622-20261130-110610-_dv13eei/weights/best.pt": "yolo_bbox_balanced_retrain_test_20261130_1457",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def emit(message):
    print(message, flush=True)
    with (OUTPUT / "evaluation.log").open("a", encoding="utf-8") as stream:
        stream.write(message + "\n")


def mapping_for(names):
    mapping = {}
    for index, name in names.items():
        normalized = name.strip().lower().replace(" ", "_")
        if normalized in ("school_zone_start", "school_zone_end"):
            normalized = "school_zone_sign"
        if normalized in ("red", "yellow", "green", "off", "wait_on"):
            normalized = "traffic_light"
        if normalized in NAMES.values():
            mapping[int(index)] = list(NAMES.values()).index(normalized)
    return mapping


def class_metrics(metric, totals, image_count, scope, supported, model_id):
    metric.process(plot=False)
    ap = {int(class_id): (float(metric.box.ap50[i]), float(metric.box.ap[i])) for i, class_id in enumerate(metric.box.ap_class_index)}
    rows = []
    selections = [(name, [index]) for index, name in NAMES.items()]
    selections += [("all", list(NAMES)), ("common4", [0, 1, 2, 3]), ("common3", [0, 1, 3])]
    for name, indices in selections:
        gt, predicted, tp, fp, fn = map(int, totals[indices].sum(axis=0))
        available = [index for index in indices if index in ap]
        precision = tp / predicted if predicted else 0.0
        recall = tp / gt if gt else 0.0
        rows.append({"model_id": model_id, "scope": scope, "class": name, "eligible": int(set(indices).issubset(supported)), "images": image_count, "ground_truth": gt, "predictions": predicted, "tp": tp, "fp": fp, "fn": fn, "precision_conf025": precision, "recall_conf025": recall, "f1_conf025": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "AP50": float(np.mean([ap[index][0] for index in available])) if available else "", "AP50_95": float(np.mean([ap[index][1] for index in available])) if available else ""})
    return rows


def cached_metrics(spec, aliases):
    source = next((OUTPUT.parent / CACHED[path] for path in aliases if path in CACHED), None)
    if source is None:
        return None
    rows = []
    original = read_csv(source / "metrics.csv")
    for scope in ("all", "avsim", "public"):
        classes = {row["class"]: row for row in original if row["scope"] == scope and row["class"] in NAMES.values()}
        for name, indices in [(name, [index]) for index, name in NAMES.items()] + [("all", list(NAMES)), ("common4", [0, 1, 2, 3]), ("common3", [0, 1, 3])]:
            parts = [classes[NAMES[index]] for index in indices]
            values = {key: sum(int(row[key]) for row in parts) for key in ("ground_truth", "predictions", "tp", "fp", "fn")}
            precision = values["tp"] / values["predictions"] if values["predictions"] else 0.0
            recall = values["tp"] / values["ground_truth"] if values["ground_truth"] else 0.0
            ap_rows = [row for row in parts if row["AP50"]]
            rows.append({"model_id": spec["model_id"], "scope": scope, "class": name, "eligible": 1, "images": int(parts[0]["images"]), **values, "precision_conf025": precision, "recall_conf025": recall, "f1_conf025": 2 * precision * recall / (precision + recall) if precision + recall else 0.0, "AP50": float(np.mean([float(row["AP50"]) for row in ap_rows])) if ap_rows else "", "AP50_95": float(np.mean([float(row["AP50_95"]) for row in ap_rows])) if ap_rows else ""})
    return rows, source


def load_frame(row):
    image = cv2.imread(str(DATA / row["image"]), cv2.IMREAD_COLOR)
    if image is None or image.shape != (640, 640, 3):
        raise ValueError(f"이미지 형식 오류: {row['image']}")
    values = [list(map(float, line.split())) for line in (DATA / row["label"]).read_text().splitlines() if line.strip()]
    labels = torch.tensor(values, dtype=torch.float32).reshape(-1, 5)
    return image, {"cls": labels[:, 0], "bboxes": xywh2xyxy(labels[:, 1:]) * 640}


def evaluate(spec, frames, targets, manifest):
    model_id = spec["model_id"]
    folder = OUTPUT / model_id
    folder.mkdir(exist_ok=True)
    scripted = spec["path"].endswith(".torchscript")
    model = torch.jit.load(spec["path"], map_location="cuda:0").eval() if scripted else YOLO(spec["path"], task=spec["task"])
    names = {int(key): value for key, value in (item.split("=", 1) for item in spec["names"].split(";"))}
    if not scripted and model.names != names:
        raise ValueError(f"모델 클래스 변경: {model_id}")
    mapping = mapping_for(names)
    supported = set(mapping.values())
    merges = len(mapping.values()) != len(supported)
    metrics = {scope: DetMetrics(names=NAMES) for scope in ("all", "avsim", "public")}
    totals = {scope: np.zeros((5, 5), dtype=np.int64) for scope in metrics}
    image_counts = Counter()
    validator = DetectionValidator(save_dir=folder, args={"plots": False, "save_json": False, "save_txt": False})
    image_rows, predictions = [], []
    inference = []
    dropped = 0
    torch.cuda.reset_peak_memory_stats(0)
    started = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(manifest), BATCH):
            chunk = frames[offset:offset + BATCH]
            if scripted:
                pixels = torch.from_numpy(np.ascontiguousarray(np.stack(chunk)[:, :, :, ::-1].transpose(0, 3, 1, 2))).to("cuda:0", dtype=torch.float32) / 255
                torch.cuda.synchronize()
                tick = perf_counter()
                raw = model(pixels)
                torch.cuda.synchronize()
                inference.append(1000 * (perf_counter() - tick) / len(chunk))
                results = non_max_suppression(raw, conf_thres=0.001, iou_thres=0.7, nc=len(names), max_det=300)
                boxes_batch = [result[:, :6].detach().cpu() for result in results]
            else:
                results = model.predict(chunk, device=0, imgsz=640, rect=False, quantize=16, conf=0.001, iou=0.7, max_det=300, augment=False, compile=False, save=False, verbose=False)
                boxes_batch = [result.boxes.data.detach().cpu() for result in results]
                inference.extend(result.speed["inference"] for result in results)
            if offset == 0:
                parameter = next(model.parameters()) if scripted else next(model.predictor.model.model.parameters())
                emit(f"device={parameter.device}; dtype={parameter.dtype}; model={model_id}; mapping={mapping}")
            for local, boxes in enumerate(boxes_batch):
                row, target = manifest[offset + local], targets[offset + local]
                boxes = boxes[torch.argsort(boxes[:, 4], descending=True)]
                keep = torch.tensor([int(value) in mapping for value in boxes[:, 5]], dtype=torch.bool)
                dropped += int((~keep).sum())
                boxes = boxes[keep].clone()
                if len(boxes):
                    boxes[:, 5] = torch.tensor([mapping[int(value)] for value in boxes[:, 5]], dtype=boxes.dtype)
                    if merges:
                        boxes = boxes[torchvision.ops.batched_nms(boxes[:, :4], boxes[:, 4], boxes[:, 5], 0.7)]
                pred = {"bboxes": boxes[:, :4], "cls": boxes[:, 5]}
                matches = validator._process_batch(pred, target)["tp"]
                fixed = boxes[boxes[:, 4] >= CONFIDENCE]
                correct = matches[boxes[:, 4].numpy() >= CONFIDENCE]
                gt = np.bincount(target["cls"].numpy().astype(int), minlength=5)
                predicted = np.bincount(fixed[:, 5].numpy().astype(int), minlength=5)
                tp = np.bincount(fixed[correct[:, 0], 5].numpy().astype(int), minlength=5)
                count = np.stack((gt, predicted, tp, predicted - tp, gt - tp), axis=1)
                stat = {"tp": matches, "conf": boxes[:, 4].numpy(), "pred_cls": boxes[:, 5].numpy(), "target_cls": target["cls"].numpy(), "target_img": np.unique(target["cls"].numpy()), "im_name": row["stem"]}
                domain = "avsim" if row["source"] == "avsim_camera" else "public"
                for scope in ("all", domain):
                    metrics[scope].update_stats(stat)
                    totals[scope] += count
                    image_counts[scope] += 1
                for index, name in NAMES.items():
                    values = dict(zip(("ground_truth", "predictions", "tp", "fp", "fn"), map(int, count[index])))
                    image_rows.append({"image": row["image"], "source": row["source"], "class": name, **values})
                for box, matched in zip(fixed.numpy(), correct[:, 0]):
                    x1, y1, x2, y2, confidence, index = box
                    predictions.append({"image": row["image"], "source": row["source"], "class": NAMES[int(index)], "confidence": float(confidence), "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2), "matched_iou50": int(matched)})
            completed = offset + len(chunk)
            if completed % 600 == 0 or completed == len(manifest):
                emit(f"model={model_id}; progress={completed}/{len(manifest)}; seconds={perf_counter() - started:.1f}")
    rows = []
    for scope, metric in metrics.items():
        rows.extend(class_metrics(metric, totals[scope], image_counts[scope], scope, supported, model_id))
    write_csv(folder / "images.csv", image_rows)
    if predictions:
        write_csv(folder / "predictions_conf025.csv", predictions)
    write_csv(folder / "metrics.csv", rows)
    runtime = {"inference_ms": float(np.mean(inference)), "wall_seconds": perf_counter() - started, "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20, "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20, "excluded_predictions_conf0001": dropped}
    emit(f"done={model_id}; runtime={runtime}")
    del model, metrics, image_rows, predictions
    gc.collect()
    torch.cuda.empty_cache()
    return rows, runtime


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU에 접근할 수 없습니다")
    dict.update(SETTINGS, {"sync": False, "wandb": False, "mlflow": False, "comet": False, "clearml": False})
    inventory = read_csv(OUTPUT / "inventory.csv")
    groups, aliases = {}, {}
    for row in inventory:
        if row["status"] == "ready":
            groups.setdefault(row["model_id"], row)
            aliases.setdefault(row["model_id"], []).append(row["path"])
    script_path = OUTPUT.parents[1] / "ros2_ws/src/team_07/models/event_signal_baseline.torchscript"
    groups["m043"] = {"model_id": "m043", "path": str(script_path), "task": "detect", "names": "0=red;1=yellow;2=green;3=off;4=wait_on"}
    aliases["m043"] = [str(script_path)]
    manifest = sorted((row for row in read_csv(DATA / "manifest.csv") if row["split"] == "test"), key=lambda row: row["stem"])
    if len(manifest) != 3150:
        raise ValueError("시험 이미지 수가 바뀌었습니다")
    frames, targets = [], []
    emit(f"models={len(groups)}; files={len(inventory) + 1}; images={len(manifest)}; batch={BATCH}; gpu={torch.cuda.get_device_name(0)}; ultralytics={ultralytics.__version__}; torch={torch.__version__}")
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (frame, target) in enumerate(pool.map(load_frame, manifest), 1):
            frames.append(frame)
            targets.append(target)
            if index % 600 == 0 or index == len(manifest):
                emit(f"preload={index}/{len(manifest)}")
    all_rows, model_rows = [], []
    for ordinal, (model_id, spec) in enumerate(groups.items(), 1):
        folder = OUTPUT / model_id
        folder.mkdir(exist_ok=True)
        state = {"model_id": model_id, "path": spec["path"], "aliases": " | ".join(aliases[model_id]), "task": spec["task"], "names": spec["names"], "status": "", "evidence": "", "inference_ms": "", "wall_seconds": "", "peak_allocated_MiB": "", "peak_reserved_MiB": "", "excluded_predictions_conf0001": "", "error": ""}
        emit(f"start={ordinal}/{len(groups)}; model={model_id}; path={spec['path']}")
        try:
            cache = cached_metrics(spec, aliases[model_id])
            if cache:
                rows, source = cache
                write_csv(folder / "metrics.csv", rows)
                state.update(status="reused_previous_evaluation", evidence=str(source))
            elif (folder / "metrics.csv").is_file():
                rows = read_csv(folder / "metrics.csv")
                state.update(status="completed_from_this_run", evidence=str(folder))
            else:
                rows, runtime = evaluate(spec, frames, targets, manifest)
                state.update(status="evaluated", evidence=str(folder), **runtime)
            all_rows.extend(rows)
            row = next(row for row in rows if row["scope"] == "all" and row["class"] == "common4")
            emit(f"result={model_id}; common4_AP50={float(row['AP50']):.5f}; common4_AP50_95={float(row['AP50_95']):.5f}; eligible={row['eligible']}")
        except Exception as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            emit(f"failed={model_id}; error={state['error']}")
            gc.collect()
            torch.cuda.empty_cache()
        model_rows.append(state)
        write_csv(OUTPUT / "models.csv", model_rows)
        if all_rows:
            write_csv(OUTPUT / "metrics.csv", all_rows)
    emit(f"finished={len(model_rows)}; failures={sum(row['status'] == 'failed' for row in model_rows)}")


if __name__ == "__main__":
    main()
