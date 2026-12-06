import csv
import gc
import hashlib
import os
from pathlib import Path

os.environ["YOLO_CONFIG_DIR"] = "/tmp/avsim-balanced-detection-test-config"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/avsim-balanced-detection-test-mpl"

import torch
import yaml

OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parents[1]
SSD = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows")
ROOTS = (
    PROJECT / "training_results",
    PROJECT / "ros2_ws/src/team_07/models",
    PROJECT / "artifacts/windows_yolo",
    SSD / "training_results",
    SSD / "models",
    Path("/mnt/c/Users/polra/Downloads/yolo26s-FT-v1-history"),
)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(4)
    groups = {}
    rows = []
    files = sorted({path for root in ROOTS if root.exists() for path in root.rglob("*.pt") if path.is_file()})
    for index, path in enumerate(files, 1):
        row = {"path": str(path), "bytes": path.stat().st_size, "model_id": "", "status": "", "task": "", "names": "", "tensor_blake2b": "", "epoch_raw": "", "date": "", "training_data": "", "training_model": "", "best_epoch_csv": "", "last_epoch_csv": "", "error": ""}
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            model = checkpoint.get("ema") or checkpoint["model"]
            names = model.names
            names = dict(enumerate(names)) if isinstance(names, (list, tuple)) else names
            names_text = ";".join(f"{key}={value}" for key, value in sorted(names.items()))
            args = checkpoint.get("train_args") or {}
            task = args.get("task") or ("pose" if "Pose" in type(model).__name__ else "detect")
            digest = hashlib.blake2b(digest_size=24)
            for key, tensor in sorted(model.state_dict().items()):
                value = tensor.detach().cpu().contiguous()
                digest.update(f"{key}|{value.dtype}|{tuple(value.shape)}|".encode())
                digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
            tensor_id = digest.hexdigest()
            group = (task, names_text, tensor_id)
            if group not in groups:
                groups[group] = f"m{len(groups) + 1:03d}"
            row.update(model_id=groups[group], status="ready", task=task, names=names_text, tensor_blake2b=tensor_id, epoch_raw=checkpoint.get("epoch", ""), date=checkpoint.get("date", ""), training_data=args.get("data", ""), training_model=args.get("model", ""))
            results_path = path.parents[1] / "results.csv"
            if results_path.is_file():
                with results_path.open(newline="", encoding="utf-8") as stream:
                    results = [{key.strip(): value.strip() for key, value in item.items()} for item in csv.DictReader(stream)]
                if results:
                    row["last_epoch_csv"] = results[-1].get("epoch", "")
                    if "metrics/mAP50-95(B)" in results[0]:
                        row["best_epoch_csv"] = max(results, key=lambda item: float(item["metrics/mAP50-95(B)"]))["epoch"]
            del model, checkpoint
        except Exception as error:
            row.update(status="load_failed", error=f"{type(error).__name__}: {error}")
        rows.append(row)
        gc.collect()
        print(f"inventory={index}/{len(files)}; model={row['model_id']}; task={row['task']}; names={row['names']}; path={path}; status={row['status']}", flush=True)
        write_csv(OUTPUT / "inventory.csv", rows)
    print(f"files={len(rows)}; unique_models={len(groups)}; failed={sum(row['status'] != 'ready' for row in rows)}", flush=True)


if __name__ == "__main__":
    main()
