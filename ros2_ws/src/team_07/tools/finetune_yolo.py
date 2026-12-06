#!/usr/bin/env python3
from __future__ import annotations

import csv
import fcntl
import os
import tempfile
from datetime import datetime
from pathlib import Path
from shutil import copyfile, disk_usage
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np
import yaml

from event_detection_settings import EVENT_5CLASS_CLASSES, EVENT_5CLASS_WEIGHTS_NAME


SSD_ROOT = Path("/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows")
MODEL_PATH = SSD_ROOT / "training_results" / "yolo26s-FT-v1-collected-20261202" / "weights" / "best.pt"
DATA_YAML = (
    Path(__file__).resolve().parents[4]
    / "datasets/preprocessed/event_detection_5class_simulation_only_20261203"
    / "data.yaml"
)
OUTPUT_ROOT = SSD_ROOT / "training_results" / "yolo26s-FT-v1-simulation-only-20261203"
EXPORTED_WEIGHTS = SSD_ROOT / "models" / EVENT_5CLASS_WEIGHTS_NAME
CACHE_ROOT = SSD_ROOT / ".cache"
RESUME_PATH: Path | None = None
EPOCHS = 500
EARLY_STOPPING_PATIENCE = 0
BATCH_SIZE = 32
GPU_DEVICE = 0
WORKERS = 8
CACHE = False
OPTIMIZER = "AdamW"
INITIAL_LEARNING_RATE = 1e-4
FINAL_LEARNING_RATE_RATIO = 1e-2

TRAIN_HYPERPARAMETERS = {
    "epochs": EPOCHS,
    "time": None,
    "imgsz": 640,
    "pretrained": True,
    "cls_remap": True,
    "freeze": None,
    "seed": 0,
    "deterministic": True,
    "fraction": 1.0,
    "classes": None,
    "rect": False,
    "multi_scale": 0.0,
    "amp": True,
    "compile": False,
    "channels_last": None,
    "quantize": None,

    "optimizer": OPTIMIZER,
    "lr0": INITIAL_LEARNING_RATE,
    "lrf": FINAL_LEARNING_RATE_RATIO,
    "cos_lr": False,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "nbs": 64,
    "warmup_epochs": 3.0,
    "warmup_momentum": 0.8,
    "warmup_bias_lr": 0.0,

    "box": 7.5,
    "cls": 0.5,
    "cls_pw": 0.10,
    "dfl": 1.5,
    "distill_model": None,
    "dis": 6.0,

    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "degrees": 0.0,
    "translate": 0.05,
    "scale": 0.20,
    "shear": 0.0,
    "perspective": 0.0,
    "flipud": 0.0,
    "fliplr": 0.0,
    "bgr": 0.0,
    "mosaic": 0.30,
    "close_mosaic": 10,
    "mixup": 0.0,
    "cutmix": 0.0,
    "augmentations": None,

    "val": True,
    "conf": None,
    "iou": None,
    "max_det": 300,
    "agnostic_nms": False,
}

DATA_IMAGE_SHAPE = (640, 640)
F1_METRIC = "metrics/F1(B)"
CHECKPOINT_RESERVE_BYTES = 256_000_000

os.environ["YOLO_CONFIG_DIR"] = str(CACHE_ROOT / "ultralytics")
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLCONFIGDIR"] = str(CACHE_ROOT / "matplotlib")
os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
os.environ["XDG_CACHE_HOME"] = str(CACHE_ROOT)
os.environ["TMPDIR"] = "/tmp"
tempfile.tempdir = "/tmp"


def read_data(yaml_path: Path = DATA_YAML) -> dict:
    if not yaml_path.is_file():
        raise FileNotFoundError(f"전처리 데이터 설정이 없습니다: {yaml_path}")
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = raw["names"]
    names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
    names = {int(index): str(name) for index, name in names.items()}
    expected = dict(enumerate(EVENT_5CLASS_CLASSES))
    if names != expected:
        raise ValueError(f"이벤트 검출 데이터 클래스가 설정과 다릅니다: {names}")

    base = (yaml_path.parent / raw.get("path", ".")).resolve()
    data = {
        "path": str(base),
        "train": str(base / raw["train"]),
        "val": str(base / raw["val"]),
        "test": str(base / raw["test"]),
        "names": names,
        "nc": len(names),
        "channels": 3,
    }
    for split in ("train", "val", "test"):
        location = Path(data[split])
        if location.is_dir() or (split == "train" and location.suffix == ".txt" and location.is_file()):
            continue
        raise FileNotFoundError(f"전처리된 {split} 이미지 경로가 없습니다: {location}")
    return data


def check_storage(location: Path) -> None:
    if disk_usage(location).free < CHECKPOINT_RESERVE_BYTES:
        raise RuntimeError("체크포인트를 저장할 디스크 여유 공간이 256 MB 미만입니다.")


def prepare_output(directory: Path, names: dict[int, str], resume: bool) -> Path:
    if not resume and directory.is_dir() and any(directory.iterdir()):
        prefix = f"{directory.name}-{datetime.now():%Y%m%d-%H%M%S}-"
        directory = Path(mkdtemp(prefix=prefix, dir=directory.parent))
        print(f"이전 학습 결과를 유지하고 새 결과를 {directory}에 저장합니다.", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    class_names = "".join(f"{names[i]}\n" for i in range(len(names)))
    (directory / "classes.txt").write_text(class_names, encoding="utf-8")
    return directory


def install_best_checkpoint(best: Path, names: dict[int, str]) -> None:
    if not best.is_file() or names != dict(enumerate(EVENT_5CLASS_CLASSES)):
        raise RuntimeError("완료된 5클래스 best 가중치를 확인할 수 없습니다")
    with TemporaryDirectory(prefix=".event_signal_", dir=EXPORTED_WEIGHTS.parent) as staging:
        target = Path(staging) / EXPORTED_WEIGHTS.name
        copyfile(best, target)
        target.replace(EXPORTED_WEIGHTS)


def main() -> None:
    for directory in (OUTPUT_ROOT.parent, EXPORTED_WEIGHTS.parent):
        directory.mkdir(parents=True, exist_ok=True)
    lock_path = OUTPUT_ROOT.with_name(f".{OUTPUT_ROOT.name}.lock")
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"같은 출력 폴더를 사용하는 학습이 실행 중입니다: {OUTPUT_ROOT}") from error
        run_training()


def run_training() -> None:
    model_path = RESUME_PATH if RESUME_PATH is not None else MODEL_PATH
    if not model_path.is_file():
        raise FileNotFoundError(f"가중치 파일이 없습니다: {model_path}")
    data = read_data()
    print(f"학습 코드 {Path(__file__).resolve()}\n데이터 {DATA_YAML} ({data['nc']}클래스)", flush=True)

    import torch
    from ultralytics import YOLO
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import get_split_fraction
    from ultralytics.models.yolo.detect.train import DetectionTrainer
    from ultralytics.utils import DEFAULT_CFG_PATH, SETTINGS, colorstr
    from ultralytics.utils.torch_utils import strip_optimizer, unwrap_model

    model = YOLO(str(model_path), task="detect")
    run_dir = OUTPUT_ROOT
    if RESUME_PATH is not None:
        checkpoint = model.ckpt or {}
        if model.names != data["names"]:
            raise ValueError("이어 학습하려면 현재 5클래스와 클래스 순서가 같아야 합니다")
        if checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
            raise ValueError("이어 학습하려면 epoch와 optimizer 상태를 담은 체크포인트가 필요합니다")
        weights_dir = model_path.resolve().parent
        if weights_dir.name == "weights":
            run_dir = weights_dir.parent
        saved_args = checkpoint.get("train_args", {})
        if saved_args.get("name") != run_dir.name or saved_args.get("data") != str(DATA_YAML):
            raise ValueError("이어 학습하려면 현재 학습 이름과 데이터 설정으로 저장된 체크포인트가 필요합니다")

    if not torch.cuda.is_available():
        raise RuntimeError("GPU에 접근할 수 있는 실행 환경이 필요합니다")
    gpu_name = torch.cuda.get_device_name(GPU_DEVICE)
    torch.cuda.reset_peak_memory_stats(GPU_DEVICE)
    dict.update(SETTINGS, {
        "datasets_dir": str(SSD_ROOT / "datasets"),
        "weights_dir": str(EXPORTED_WEIGHTS.parent),
        "runs_dir": str(OUTPUT_ROOT.parent),
        "sync": False,
        "clearml": False,
        "comet": False,
        "dvc": False,
        "mlflow": False,
        "raytune": False,
        "tensorboard": False,
        "wandb": False,
    })

    class LocalYOLODataset(YOLODataset):
        def get_labels(self):
            labels = []
            for image_file in self.im_files:
                image = Path(image_file)
                split = image.parent.name
                label_file = image.parents[2] / "labels" / split / f"{image.stem}.txt"
                if not label_file.is_file():
                    raise FileNotFoundError(f"이미지에 대응하는 라벨이 없습니다: {label_file}")

                rows = []
                for line_number, line in enumerate(label_file.read_text(encoding="utf-8").splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        row = [float(value) for value in line.split()]
                    except ValueError as error:
                        raise ValueError(f"라벨 숫자 형식 오류: {label_file}:{line_number}") from error
                    if len(row) != 5 or not np.isfinite(row).all():
                        raise ValueError(f"검출 라벨 형식 오류: {label_file}:{line_number}")
                    class_id, cx, cy, width, height = row
                    if (not class_id.is_integer() or not 0 <= class_id < data["nc"]
                            or min(cx, cy, width, height) < 0 or max(cx, cy, width, height) > 1
                            or min(width, height) <= 0
                            or cx - width / 2 < -2e-6 or cy - height / 2 < -2e-6
                            or cx + width / 2 > 1 + 2e-6 or cy + height / 2 > 1 + 2e-6):
                        raise ValueError(f"검출 라벨 좌표 범위 오류: {label_file}:{line_number}")
                    rows.append(row)

                boxes = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
                labels.append({
                    "im_file": image_file,
                    "shape": DATA_IMAGE_SHAPE,
                    "cls": boxes[:, :1],
                    "bboxes": boxes[:, 1:],
                    "segments": [],
                    "keypoints": None,
                    "normalized": True,
                    "bbox_format": "xywh",
                })
            return labels

    class LocalTrainer(DetectionTrainer):
        def get_dataset(self):
            if self.args.single_cls:
                raise ValueError("이 학습은 5개 클래스를 유지해야 합니다")
            return data

        def build_dataset(self, img_path, mode="train", batch=None):
            stride = max(int(unwrap_model(self.model).stride.max()), 32)
            split = "train" if mode == "train" else self.args.split
            fraction = get_split_fraction(self.args.fraction, split)
            if split == "train" and Path(img_path).is_file() and (fraction != 1.0 or self.args.classes is not None):
                raise ValueError("균형 train 목록은 전체 이미지와 5개 클래스의 모든 라벨을 사용해야 합니다")
            return LocalYOLODataset(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == "train",
                hyp=self.args,
                rect=self.args.rect or mode == "val",
                cache=self.args.cache,
                single_cls=False,
                stride=stride,
                pad=0.0,
                prefix=colorstr(f"{mode}: "),
                task="detect",
                classes=self.args.classes,
                data=self.data,
                fraction=fraction,
                tile=False,
            )

        def get_model(self, cfg=None, weights=None, verbose=True):
            if weights is not None and isinstance(getattr(weights, "names", None), dict):
                weights.names = {key: name.replace(" ", "_") for key, name in weights.names.items()}
            return super().get_model(cfg=cfg, weights=weights, verbose=verbose)

        def validate(self):
            metrics, fitness = super().validate()
            if metrics is not None:
                class_f1 = self.validator.metrics.box.f1
                metrics[F1_METRIC] = float(np.mean(class_f1)) if len(class_f1) else 0.0
                print(f"Validation macro F1@0.50: {metrics[F1_METRIC]:.5f}", flush=True)
            return metrics, fitness

        def save_metrics(self, metrics):
            if self.csv.is_file():
                with self.csv.open(newline="", encoding="utf-8") as stream:
                    reader = csv.DictReader(stream)
                    old_rows = list(reader) if F1_METRIC not in (reader.fieldnames or []) else None
                if old_rows is not None:
                    temporary = self.csv.with_suffix(".csv.tmp")
                    with temporary.open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=["epoch", "time", *metrics])
                        writer.writeheader()
                        writer.writerows(old_rows)
                    temporary.replace(self.csv)
            return super().save_metrics(metrics)

        def final_eval(self):
            last_metrics = strip_optimizer(self.last) if self.last.exists() else {}
            if self.best.exists():
                strip_optimizer(self.best, updates={"train_results": last_metrics.get("train_results")})

        def save_model(self):
            check_storage(self.save_dir)
            return super().save_model()

    check_storage(run_dir if run_dir.is_dir() else OUTPUT_ROOT.parent)
    run_dir = prepare_output(run_dir, data["names"], resume=RESUME_PATH is not None)
    options = {"cfg": str(DEFAULT_CFG_PATH), **TRAIN_HYPERPARAMETERS} if RESUME_PATH is None else {"resume": True}
    print(f"GPU {gpu_name} | 가중치 {model_path} | 학습 결과 {run_dir}", flush=True)
    model.train(
        trainer=LocalTrainer,
        data=str(DATA_YAML),
        device=GPU_DEVICE,
        patience=EARLY_STOPPING_PATIENCE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        cache=CACHE,
        project=str(run_dir.parent),
        name=run_dir.name,
        save_dir=str(run_dir),
        **options,
    )

    trainer = model.trainer
    install_best_checkpoint(trainer.best, model.names)
    metrics = trainer.metrics or {}
    metric_names = (
        "metrics/precision(B)",
        "metrics/recall(B)",
        F1_METRIC,
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    )
    rendered = [f"- {key}: {float(metrics[key]):.6f}" for key in metric_names if key in metrics]
    README = trainer.save_dir / "README.egm.md"
    README.write_text(
        "\n".join([
            "# YOLO26s main/sub 공통 검출 모델",
            "",
            "main/M3의 차량 신호등 몸체와 sub 이벤트의 물체를 같은 모델로 검출합니다. OpenCV는 주행 중 신호등 상자 안에서 점등 색을 판독합니다.",
            "",
            f"- 실행 시 불러온 가중치는 `{model_path}`입니다.",
            f"- 데이터 설정은 `{DATA_YAML}`이며 train 입력은 `{data['train']}`입니다.",
            f"- epochs {trainer.args.epochs}, batch {trainer.batch_size}, imgsz {trainer.args.imgsz}, "
            f"optimizer {trainer.args.optimizer}, lr0 {trainer.args.lr0}, AMP 설정 {trainer.args.amp}입니다.",
            f"- 클래스는 {', '.join(EVENT_5CLASS_CLASSES)}입니다.",
            f"- 완료된 best 가중치를 SSD의 `{EXPORTED_WEIGHTS}`에 복사했습니다.",
            "- 지표는 출처별 부분 라벨과 기존 자동 라벨을 포함한 검증 자료를 기준으로 계산했습니다.",
            f"- {trainer.epoch + 1} epoch까지 진행했습니다. 학습 중 GPU 메모리 할당은 최대 "
            f"{torch.cuda.max_memory_allocated(GPU_DEVICE) / 1e9:.3f} GB, "
            f"예약은 최대 {torch.cuda.max_memory_reserved(GPU_DEVICE) / 1e9:.3f} GB였습니다.",
            "",
            "## 마지막 validation 지표",
            "",
            "F1(B)는 validation 정답이 있는 클래스별 F1의 평균입니다. IoU 0.50에서 기존 precision·recall과 같은 신뢰도 기준을 사용하며, 평균 P/R로 다시 계산한 값은 아닙니다.",
            "",
            *(rendered or ["Validation 지표를 읽을 수 없습니다."]),
            "",
        ]), encoding="utf-8")
    print(f"학습 완료. 결과: {trainer.save_dir}")


if __name__ == "__main__":
    main()
