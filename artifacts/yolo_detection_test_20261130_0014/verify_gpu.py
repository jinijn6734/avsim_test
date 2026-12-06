import csv
import os
from datetime import datetime
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from zoneinfo import ZoneInfo

os.environ["YOLO_CONFIG_DIR"] = "/tmp/avsim-detection-test-config"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/avsim-detection-test-mpl"

import cv2
import pynvml
import torch
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

from evaluate import DATA, NAMES, OUTPUT, WEIGHTS


def main():
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    dict.update(SETTINGS, {"sync": False, "wandb": False, "mlflow": False, "comet": False, "clearml": False})
    messages = []

    def report(message):
        messages.append(message)
        print(message, flush=True)

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    samples = []

    def sample(phase):
        memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
        utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
        samples.append({"time_kst": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(), "phase": phase, "gpu_used_MiB": memory.used / 2**20, "gpu_utilization_percent": utilization.gpu})

    sample("before_load")
    saved = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    saved_model = saved.get("ema") or saved["model"]
    saved_state = saved_model.state_dict()
    model = YOLO(str(WEIGHTS), task="detect")
    loaded_state = model.model.state_dict()
    different = [name for name, tensor in saved_state.items() if name not in loaded_state or not torch.equal(tensor.float().cpu(), loaded_state[name].float().cpu())]
    if different or saved_state.keys() != loaded_state.keys() or model.names != NAMES:
        raise RuntimeError(f"체크포인트와 불러온 모델이 다릅니다: {different}")
    report(f"weights={WEIGHTS}; epoch={saved['epoch'] + 1}; date={saved['date']}")
    report(f"independent_checkpoint_comparison=all_{len(saved_state)}_state_tensors_identical; names={model.names}")
    del saved_state, saved_model, saved
    torch.cuda.set_device(0)
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(0)
    frame = cv2.imread(str(DATA / "images/test/avlight_691503446_000001_0000.00m.png"))
    batch = [frame] * 4
    options = dict(device=0, imgsz=640, rect=False, quantize=16, conf=0.001, iou=0.7, max_det=300, augment=False, compile=False, save=False, verbose=False)
    results = model.predict(batch, **options)
    torch.cuda.synchronize(0)
    backend = model.predictor.model
    parameter = next(backend.model.parameters())
    report(f"predictor_device={backend.device}; parameter_device={parameter.device}; parameter_dtype={parameter.dtype}; output_device={results[0].boxes.data.device}")
    report(f"parameters={sum(value.numel() for value in backend.model.parameters())}; first_image_detections={len(results[0].boxes)}")
    if parameter.device.type != "cuda" or results[0].boxes.data.device.type != "cuda":
        raise RuntimeError("실제 모델 파라미터 또는 검출 출력이 CUDA에 없습니다")
    sample("after_load_and_warmup")
    done = Event()

    def monitor():
        while not done.is_set():
            sample("continuous_inference")
            done.wait(0.2)

    watcher = Thread(target=monitor)
    watcher.start()
    batches = 0
    started = perf_counter()
    try:
        while perf_counter() - started < 12:
            results = model.predict(batch, **options)
            batches += 1
        torch.cuda.synchronize(0)
    finally:
        done.set()
        watcher.join()
    sample("after_inference")
    elapsed = perf_counter() - started
    active = [sample for sample in samples if sample["phase"] == "continuous_inference"]
    report(f"continuous_inference_seconds={elapsed:.3f}; batches={batches}; images={batches * 4}")
    report(f"gpu_whole_device_before_MiB={samples[0]['gpu_used_MiB']:.1f}; gpu_whole_device_peak_MiB={max(sample['gpu_used_MiB'] for sample in active):.1f}")
    report(f"continuous_inference_gpu_utilization_min={min(sample['gpu_utilization_percent'] for sample in active)}%; max={max(sample['gpu_utilization_percent'] for sample in active)}%; mean={sum(sample['gpu_utilization_percent'] for sample in active) / len(active):.1f}%")
    report(f"torch_peak_allocated_MiB={torch.cuda.max_memory_allocated(0) / 2**20:.1f}; torch_peak_reserved_MiB={torch.cuda.max_memory_reserved(0) / 2**20:.1f}")
    with (OUTPUT / "gpu_verification.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
    (OUTPUT / "gpu_verification.log").write_text("\n".join(messages) + "\n", encoding="utf-8")
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
