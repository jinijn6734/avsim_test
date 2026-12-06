import math
from dataclasses import dataclass, replace

import numpy as np

from .road_vision import RoadView
from .route import SENSOR_TIMEOUT
from .signal_state import SIGNAL_CONFIDENCE, forward_signal, signal_center_x

CLASS_NAMES = ("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")
SIGNAL_ID = CLASS_NAMES.index("traffic_light")
SCHOOL_SIGN_ID = CLASS_NAMES.index("school_zone_sign")
FRAME_BUFFER_SIZE = 10
FRAME_MAX_AGE_NS = round(SENSOR_TIMEOUT * 1_000_000_000)


def frame_key(header):
    stamp = header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec, header.frame_id


@dataclass(frozen=True)
class CameraFrame:
    key: tuple[int, str]
    received_at: float
    image: np.ndarray
    view: RoadView
    camera_k: np.ndarray | None
    progress_m: float | None


@dataclass(frozen=True)
class DetectedObject:
    class_id: int
    class_name: str
    score: float
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class DetectedScene:
    frame: CameraFrame
    view: RoadView
    school_sign: bool
    objects: tuple[DetectedObject, ...]


def decoded_objects(detections, width, height):
    for detection in detections:
        class_id, name, score = detection.class_id, detection.class_name, detection.score
        if not 0 <= class_id < len(CLASS_NAMES) or name != CLASS_NAMES[class_id]:
            continue
        if not SIGNAL_CONFIDENCE <= score <= 1.0:
            continue
        center, size = detection.bbox.center.position, detection.bbox.size
        x, y, w, h = center.x, center.y, size.x, size.y
        if not all(map(math.isfinite, (x, y, w, h))) or min(w, h) <= 0:
            continue
        left, top = max(0.0, x - w / 2), max(0.0, y - h / 2)
        right, bottom = min(width, x + w / 2), min(height, y + h / 2)
        if left < right and top < bottom:
            yield DetectedObject(class_id, name, score, (left, top, right, bottom))


class YoloFrames:
    def __init__(self):
        self.clear()

    def clear(self):
        self._images = {}
        self._pending = {}
        self._latest_key = None
        self._scene = None

    def starts_new_stream(self, key):
        return self._latest_key is not None and (key[0] < self._latest_key[0] or key[1] != self._latest_key[1])

    def add_image(self, frame):
        if frame.key[0] <= 0 or frame.key == self._latest_key:
            return None
        self._latest_key = frame.key
        queued = self._pending.pop(frame.key, None)
        if queued is not None:
            msg, received_at = queued
            if frame.received_at - received_at <= SENSOR_TIMEOUT:
                return self._match(frame, msg, frame.received_at)
        self._store(self._images, frame.key, frame)

    def add_detections(self, msg, now):
        key = frame_key(msg.header)
        if key[0] <= 0 or (self._scene is not None and key[0] <= self._scene.frame.key[0]):
            return None
        frame = self._images.pop(key, None)
        if frame is not None:
            return self._match(frame, msg, now)
        if self._latest_key is not None and (key[1] != self._latest_key[1] or key[0] <= self._latest_key[0]):
            return None
        self._store(self._pending, key, (msg, now))

    def current(self, now):
        if self._scene is not None and self._fresh(self._scene.frame, now):
            return self._scene
        return None

    def _fresh(self, frame, now):
        return (now - frame.received_at <= SENSOR_TIMEOUT
                and self._latest_key[0] - frame.key[0] <= FRAME_MAX_AGE_NS)

    def _match(self, frame, msg, now):
        if not self._fresh(frame, now):
            return None
        fresh_sequence = self.current(now) is not None
        height, width = frame.image.shape[:2]
        objects = tuple(decoded_objects(msg.detections, width, height))
        boxes = ((*obj.box, obj.score, obj.class_id) for obj in objects)
        cx = signal_center_x(width, frame.camera_k)
        signal, lamp = forward_signal(frame.image, boxes, (SIGNAL_ID,), cx)
        view = replace(frame.view, signal=signal, lamp=lamp)
        school_sign = any(obj.class_id == SCHOOL_SIGN_ID for obj in objects)
        self._scene = DetectedScene(frame, view, school_sign, objects)
        return self._scene, fresh_sequence

    @staticmethod
    def _store(cache, key, item):
        cache[key] = item
        if len(cache) > FRAME_BUFFER_SIZE:
            del cache[next(iter(cache))]
