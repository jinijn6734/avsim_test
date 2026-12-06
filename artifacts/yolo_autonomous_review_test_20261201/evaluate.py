import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
RUN = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/training_results/yolo26s-FT-v1-autonomous-review-20261201")
PREVIOUS = ROOT / "artifacts/yolo_all_weights_comparison_20261130/evaluate_all.py"

specification = importlib.util.spec_from_file_location("previous_evaluation", PREVIOUS)
evaluation = importlib.util.module_from_spec(specification)
specification.loader.exec_module(evaluation)
evaluation.OUTPUT = OUTPUT


def main():
    evaluation.cv2.setNumThreads(2)
    evaluation.torch.set_num_threads(4)
    if not evaluation.torch.cuda.is_available():
        raise RuntimeError("GPU에 접근할 수 없습니다")
    dict.update(evaluation.SETTINGS, {"sync": False, "wandb": False, "mlflow": False, "comet": False, "clearml": False})
    manifest = sorted((row for row in evaluation.read_csv(evaluation.DATA / "manifest.csv") if row["split"] == "test"), key=lambda row: row["stem"])
    if len(manifest) != 3150:
        raise ValueError("기존 시험 이미지 수가 바뀌었습니다")
    training = evaluation.read_csv(RUN / "results.csv")
    if len(training) != 500 or int(training[-1]["epoch"]) != 500:
        raise ValueError("완료된 500 epoch 실행을 확인할 수 없습니다")
    evaluation.emit(f"test_images={len(manifest)}; models=best,last; batch={evaluation.BATCH}; confidence={evaluation.CONFIDENCE}; GPU={evaluation.torch.cuda.get_device_name(0)}; torch={evaluation.torch.__version__}; ultralytics={evaluation.ultralytics.__version__}")
    evaluation.emit(f"training_best_validation_map95={max(training, key=lambda row: float(row['metrics/mAP50-95(B)']))}")
    frames, targets = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for index, (frame, target) in enumerate(pool.map(evaluation.load_frame, manifest), 1):
            frames.append(frame)
            targets.append(target)
            if index % 600 == 0 or index == len(manifest):
                evaluation.emit(f"preload={index}/{len(manifest)}")
    all_rows, metadata = [], []
    for kind in ("best", "last"):
        path = RUN / "weights" / f"{kind}.pt"
        checkpoint = evaluation.torch.load(path, map_location="cpu", weights_only=False)
        info = {"model_id": f"new_{kind}", "path": str(path), "date": checkpoint.get("date"),
                "checkpoint_epoch": checkpoint.get("epoch"), "best_fitness": checkpoint.get("best_fitness"),
                "optimizer_present": checkpoint.get("optimizer") is not None,
                "training_data": checkpoint.get("train_args", {}).get("data", ""),
                "completed_epochs": len(training)}
        evaluation.emit(f"checkpoint={info}")
        del checkpoint
        model_spec = {"model_id": info["model_id"], "path": str(path), "task": "detect",
                      "names": ";".join(f"{index}={name}" for index, name in evaluation.NAMES.items())}
        rows, runtime = evaluation.evaluate(model_spec, frames, targets, manifest)
        metadata.append({**info, **runtime})
        all_rows.extend(rows)
        evaluation.write_csv(OUTPUT / "metrics.csv", all_rows)
        evaluation.write_csv(OUTPUT / "models.csv", metadata)
        for scope in ("all", "avsim", "public"):
            for mode in ("common4", "all"):
                row = next(row for row in rows if row["scope"] == scope and row["class"] == mode)
                evaluation.emit(f"result={info['model_id']}; scope={scope}; mode={mode}; metrics={row}")
    evaluation.emit("finished=2; failures=0")


if __name__ == "__main__":
    main()
