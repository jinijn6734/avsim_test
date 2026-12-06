import math
import os
from pathlib import Path

from .image_preprocessing import IMAGE_SIZE, letterbox_bgr
from .signal_color_candidate import classify_signal_color

UNKNOWN_SIGNAL = ("unknown", None)
SIGNAL_CONFIDENCE = 0.25
SIGNAL_ROI_HALF_WIDTH = 0.31
SIGNAL_ROI_BOTTOM = 0.44
MIN_SIGNAL_SHORT_SIDE = 8.0
MIN_SIGNAL_LONG_SIDE = 16.0


def signal_center_x(width, camera_k):
    if camera_k is not None and 0 < camera_k[0, 2] < width:
        return float(camera_k[0, 2])
    return width / 2


def signal_roi(width, height, cx):
    half_width = width * SIGNAL_ROI_HALF_WIDTH
    left = max(0, math.ceil(cx - half_width))
    right = min(width - 1, math.floor(cx + half_width))
    return left, 0, right, math.floor(height * SIGNAL_ROI_BOTTOM)


def is_near_signal(box, width, height, roi):
    left, top, right, bottom = box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    x1, y1, x2, y2 = roi
    if not (x1 <= center_x <= x2 and y1 <= center_y <= y2):
        return False
    horizontal = (right - left) * 640 / width
    vertical = (bottom - top) * 480 / height
    return min(horizontal, vertical) >= MIN_SIGNAL_SHORT_SIDE and max(horizontal, vertical) >= MIN_SIGNAL_LONG_SIDE


def forward_signal(image, boxes, signal_ids, cx, content_bounds=None):
    x0, y0, x_end, y_end = content_bounds or (0, 0, image.shape[1], image.shape[0])
    width, height = x_end - x0, y_end - y0
    x_min, y_min, x_max, y_max = signal_roi(width, height, cx - x0)
    roi = (x_min + x0, y_min + y0, x_max + x0, y_max + y0)
    candidates = []
    for x1, y1, x2, y2, confidence, cls in boxes:
        if cls not in signal_ids or not (SIGNAL_CONFIDENCE <= confidence <= 1.0):
            continue
        if not all(map(math.isfinite, (x1, y1, x2, y2))):
            continue
        left, top = max(x0, math.floor(x1)), max(y0, math.floor(y1))
        right, bottom = min(x_end, math.ceil(x2)), min(y_end, math.ceil(y2))
        if right <= left or bottom <= top:
            continue
        box = left, top, right, bottom
        if not is_near_signal(box, width, height, roi):
            continue
        offset = abs((left + right) / 2 - cx) / width
        score = confidence * (1.0 - 2.0 * offset) * (bottom - top)
        candidates.append((score, box))
    if not candidates:
        return UNKNOWN_SIGNAL
    score, box = max(candidates, key=lambda item: item[0])
    left, top, right, bottom = box
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    for rank, (x1, y1, x2, y2) in candidates:
        if rank >= 0.85 * score and not (x1 <= center_x < x2 and y1 <= center_y < y2):
            return UNKNOWN_SIGNAL
    color = (classify_signal_color(image, box, content_bounds=content_bounds)
             if content_bounds else classify_signal_color(image, box))
    return color, (left, top, right - left, bottom - top, center_x)


class SignalStateDetector:
    def __init__(self, weights):
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(weights)
        os.environ.setdefault("YOLO_OFFLINE", "true")
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        names = {index: name.lower().replace(" ", "_") for index, name in self.model.names.items()}
        self.signal_ids = [index for index, name in names.items() if name == "traffic_light"]
        sign_names = {"school_zone_sign", "school_zone_start", "school_zone_end"}
        self.school_sign_ids = [index for index, name in names.items() if name in sign_names]
        if not self.signal_ids:
            raise ValueError(f"차량 신호등 위치 클래스 traffic_light가 필요합니다: {self.model.names}")
        self.gpu = torch.cuda.is_available()
        if self.gpu:
            capacity = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, 3_000_000_000 / capacity), 0)
        else:
            torch.set_num_threads(min(4, torch.get_num_threads()))

    def predict(self, image, camera_k=None):
        signal, _ = self.predict_scene(image, camera_k)
        return signal

    def predict_scene(self, image, camera_k=None):
        canvas, geo = letterbox_bgr(image)
        cx = geo.left + signal_center_x(geo.width, camera_k) * geo.resized_width / geo.width
        bounds = (geo.left, geo.top, geo.left + geo.resized_width, geo.top + geo.resized_height)
        result = self.model.predict(
            canvas, imgsz=IMAGE_SIZE, rect=False, device=0 if self.gpu else "cpu",
            quantize=16 if self.gpu else 32, classes=self.signal_ids + self.school_sign_ids, conf=SIGNAL_CONFIDENCE,
            augment=False, verbose=False, save=False,
        )[0]
        boxes = result.boxes.data.cpu().tolist()
        sign_seen = any(cls in self.school_sign_ids and SIGNAL_CONFIDENCE <= confidence <= 1.0
                        and all(map(math.isfinite, (x1, y1, x2, y2)))
                        and max(bounds[0], x1) < min(bounds[2], x2) and max(bounds[1], y1) < min(bounds[3], y2)
                        for x1, y1, x2, y2, confidence, cls in boxes)
        color, box = forward_signal(canvas, boxes, self.signal_ids, cx, bounds)
        if box is None:
            return (color, None), sign_seen
        x, y, w, h, _ = box
        left, top, right, bottom = geo.restore_boxes([[x, y, x + w, y + h]])[0]
        left, top = math.floor(left), math.floor(top)
        right, bottom = math.ceil(right), math.ceil(bottom)
        return (color, (left, top, right - left, bottom - top, (left + right) / 2)), sign_seen
