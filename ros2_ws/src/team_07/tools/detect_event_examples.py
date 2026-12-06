"""docs의 미션 예시 이미지 9장에 파인튜닝한 YOLO26s를 적용한다."""

import os
import sys
from pathlib import Path
from threading import Event, Thread

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE))
MODEL = PROJECT / "training_results/yolo26s-4class-FT/weights/best.pt"
SOURCE = PROJECT / "docs/assignment/events"
OUTPUT = PACKAGE / "detection_results/yolo26s-4class-FT-events"
TASK = "detect"
IMAGES = (
    "late-crosser", "crosswalk-waiter", "jaywalker",
    "unsignalized-crossing", "occluded-child", "lead-vehicle",
    "stopped-car", "cones", "school-zone",
)
os.environ["YOLO_CONFIG_DIR"] = "/tmp/avsim-yolo-config"
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/avsim-matplotlib"

import cv2
import numpy as np
import pynvml
import torch
import ultralytics
from PIL import Image, ImageDraw
from ultralytics import YOLO
from ultralytics.engine.results import Results

from team_07.image_preprocessing import IMAGE_SIZE, letterbox_bgr, read_bgr


def predict_frame(model, frame, source):
    """OpenCV letterbox를 모델에 넣고 검출·자세 좌표를 원본 영상으로 되돌립니다."""
    processed, geometry = letterbox_bgr(frame)
    result = model.predict(
        source=processed, device=0, imgsz=IMAGE_SIZE, rect=True,
        quantize=16, conf=0.25, augment=False, compile=False,
        save=False, verbose=False,
    )[0]

    boxes = result.boxes.data
    restored_xyxy = geometry.restore_boxes(boxes[:, :4].detach().cpu().numpy())
    boxes = boxes.clone()
    boxes[:, :4] = torch.as_tensor(
        np.ascontiguousarray(restored_xyxy), device=boxes.device, dtype=boxes.dtype
    )

    keypoints = None
    if result.keypoints is not None:
        points = result.keypoints.data
        restored_points = geometry.restore_keypoints(points.detach().cpu().numpy())
        keypoints = torch.as_tensor(
            np.ascontiguousarray(restored_points), device=points.device, dtype=points.dtype
        )

    # YOLO에 전달한 영상은 640×640이므로 기본 Results의 좌표도 이 크기 기준입니다.
    # 원본 영상과 원본 크기 좌표로 새 Results를 만들어 plot()과 이후 처리가 맞게 합니다.
    return Results(
        orig_img=frame,
        path=str(source),
        names=result.names,
        boxes=boxes,
        keypoints=keypoints,
        speed=result.speed,
    )


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f"다운로드한 가중치가 필요합니다: {MODEL}")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU 접근이 가능한 환경에서 실행해야 합니다.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pynvml.nvmlInit()
    gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
    baseline = pynvml.nvmlDeviceGetMemoryInfo(gpu).used
    gpu_peak = [baseline]
    done = Event()

    def sample_gpu():
        while not done.is_set():
            gpu_peak[0] = max(gpu_peak[0], pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
            done.wait(0.05)

    monitor = Thread(target=sample_gpu, daemon=True)
    monitor.start()
    rows = []
    sheet = Image.new("RGB", (640 * 3, 506 * 3), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        # 전체 프로세스 제한이 아닌 PyTorch allocator의 3 GB 한도다.
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(3_000_000_000 / total, 0)
        torch.cuda.reset_peak_memory_stats(0)
        model = YOLO(str(MODEL), task=TASK)
        class_names = ", ".join(f"{index}: {label}" for index, label in model.names.items())
        for index, name in enumerate(IMAGES):
            source = SOURCE / f"{name}.jpg"
            frame = read_bgr(source)
            result = predict_frame(model, frame, source)
            torch.cuda.synchronize(0)
            boxes = result.boxes.cpu()
            detected = [
                f"{result.names[int(label)]} {float(conf):.2f}"
                for label, conf in zip(boxes.cls, boxes.conf)
            ]
            if result.keypoints is not None:
                counts = (result.keypoints.conf.cpu() >= 0.5).sum(dim=1).tolist()
                detected = [f"{item} (keypoints >=0.5: {count}/17)" for item, count in zip(detected, counts)]
            details = ", ".join(detected) or "없음"
            annotated = result.plot(line_width=2, font_size=12)
            cv2.imwrite(str(OUTPUT / f"{name}.jpg"), annotated)
            col, row = index % 3, index // 3
            sheet.paste(Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)), (col * 640, row * 506 + 26))
            draw.text((col * 640 + 8, row * 506 + 7), name, fill="black")
            rows.append(f"| [{name}]({name}.jpg) | {details} | {result.speed['inference']:.1f} |")
            print(f"{name}: {details}", flush=True)
        allocated = torch.cuda.max_memory_allocated(0)
        reserved = torch.cuda.max_memory_reserved(0)
    finally:
        done.set()
        monitor.join()
        pynvml.nvmlShutdown()

    sheet.save(OUTPUT / "overview.jpg", quality=92)
    mib = 1024 ** 2
    report = [
        f"# {MODEL.stem} 미션 예시 이미지 검출",
        "",
        "입력은 docs/assignment/events의 기존 이미지 9장입니다. 시뮬레이터는 실행하지 않았습니다.",
        "정차 차량과 콘은 같은 미션 종류입니다. 결과는 물체 검출이며 이벤트 행동 판정이나 mAP 평가가 아닙니다.",
        "",
        f"- 환경: ultralytics {ultralytics.__version__}, torch {torch.__version__}",
        f"- 가중치: `{MODEL.relative_to(PROJECT)}`",
        f"- 모델 클래스: {class_names}",
        f"- GPU: {torch.cuda.get_device_name(0)}",
        f"- 설정: {MODEL.stem}, task={TASK}, 단일 이미지, imgsz=640, rect=True, FP16(quantize=16), conf=0.25",
        "- 입력 흐름: 원본 BGR → OpenCV 640×640 letterbox → YOLO. 출력 상자·자세 좌표는 원본 크기로 복원합니다.",
        "- 클래스 필터 없음. 모델에 등록된 전체 클래스의 결과입니다. 자세 추정의 지점 수는 신뢰도 0.5 이상만 셉니다.",
        f"- PyTorch 최대 할당: {allocated / mib:.1f} MiB / 최대 예약: {reserved / mib:.1f} MiB",
        f"- GPU 전체 사용량: 추론 준비 전 {baseline / mib:.1f} MiB / 50 ms 간격 관측 최고 {gpu_peak[0] / mib:.1f} MiB",
        "- GPU 전체 사용량은 다른 프로그램을 포함합니다. 위 수치를 YOLO 프로세스 단독 사용량으로 해석하지 않습니다.",
        "- 추론 시간은 라이브러리가 보고한 값이며 전처리·후처리·모델 초기화 시간을 제외합니다.",
        "",
        "![전체 검출 결과](overview.jpg)",
        "",
        "| 이미지 | 클래스와 신뢰도 | 추론 시간(ms) |",
        "|---|---|---|",
        *rows,
    ]
    (OUTPUT / "README.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report[:13]), flush=True)
    print(f"결과: {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
