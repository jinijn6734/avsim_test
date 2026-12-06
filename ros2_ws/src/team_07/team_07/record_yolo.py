import csv
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from yolo_msgs.msg import DetectionArray

from .driver import CAMERA_QOS, to_bgr
from .route import SENSOR_TIMEOUT
from .settings import (
    CAMERA_IMAGE_TOPIC, YOLO_DETECTION_TOPIC, YOLO_IOU, YOLO_RECORDER_NODE_NAME,
    YOLO_SAMPLE_PERIOD, configured_domain_id,
)
from .signal_state import SIGNAL_CONFIDENCE
from .yolo_scene import CLASS_NAMES, FRAME_BUFFER_SIZE, decoded_objects, frame_key


def wall_time():
    return datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S.%f KST")


class YoloRecorder(Node):
    def __init__(self):
        super().__init__(YOLO_RECORDER_NODE_NAME)
        output = self.declare_parameter("output_dir", "").value
        model = self.declare_parameter("model_path", "").value
        if not output or not model:
            raise ValueError("launch 파일에서 기록 폴더와 설치 모델 경로를 전달해야 합니다")
        if not Path(model).is_file():
            raise FileNotFoundError(f"기록할 모델이 없습니다: {model}")
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        for name in ("raw", "annotated"):
            (self.output / name).mkdir()
        self._frames_file = (self.output / "frames.csv").open("x", newline="", encoding="utf-8")
        self._objects_file = (self.output / "detections.csv").open("x", newline="", encoding="utf-8")
        self._log_file = (self.output / "session.log").open("x", encoding="utf-8")
        self._frame_writer = csv.DictWriter(self._frames_file, fieldnames=(
            "sample", "wall_time_kst", "elapsed_s", "stream", "camera_stamp_ns", "frame_id",
            "detection_stamp_ns", "detection_status", "camera_age_ms", "detection_minus_camera_receive_ms",
            "received_detections", "saved_detections", *CLASS_NAMES, "raw_image", "annotated_image",
        ))
        self._object_writer = csv.DictWriter(self._objects_file, fieldnames=(
            "sample", "camera_stamp_ns", "frame_id", "class_id", "class_name", "confidence",
            "x1", "y1", "x2", "y2",
        ))
        self._frame_writer.writeheader()
        self._object_writer.writeheader()
        with (self.output / "model.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("setting", "value"))
            writer.writerows((
                ("model_path", model), ("model_bytes", Path(model).stat().st_size),
                ("classes", ";".join(CLASS_NAMES)), ("confidence", SIGNAL_CONFIDENCE),
                ("nms_iou", YOLO_IOU), ("sample_period_s", YOLO_SAMPLE_PERIOD),
                ("camera_topic", CAMERA_IMAGE_TOPIC), ("detections_topic", YOLO_DETECTION_TOPIC),
                ("sampling_clock", "wall_monotonic"), ("started_kst", wall_time()),
            ))
        self.started = time.monotonic()
        self.next_sample = self.started
        self.count = 0
        self.stream = 0
        self._images = {}
        self._detections = {}
        self._latest = None
        self._matched = None
        self.create_subscription(Image, CAMERA_IMAGE_TOPIC, self.on_image, CAMERA_QOS)
        self.create_subscription(DetectionArray, YOLO_DETECTION_TOPIC, self.on_detections, CAMERA_QOS)
        self.create_timer(0.1, self.sample)
        self._log(f"model={model}; sample_period={YOLO_SAMPLE_PERIOD}s; output={self.output}")

    def _log(self, message):
        self._log_file.write(f"{wall_time()} {message}\n")
        self._log_file.flush()
        self.get_logger().info(message)

    def on_image(self, msg):
        key = frame_key(msg.header)
        if self._latest is not None:
            previous = frame_key(self._latest[0].header)
            if key[0] < previous[0] or key[1] != previous[1]:
                self._images.clear()
                self._detections.clear()
                self._matched = None
                self.stream += 1
                self._log(f"camera_stream_reset={self.stream}")
        self._latest = (msg, time.monotonic())
        self._store(self._images, key, self._latest)
        self._pair(key)

    def on_detections(self, msg):
        key = frame_key(msg.header)
        self._store(self._detections, key, (msg, time.monotonic()))
        self._pair(key)

    @staticmethod
    def _store(cache, key, value):
        cache[key] = value
        if len(cache) > FRAME_BUFFER_SIZE:
            del cache[next(iter(cache))]

    def _pair(self, key):
        if key[0] <= 0 or key not in self._images or key not in self._detections:
            return
        if self._matched is not None and key[0] <= frame_key(self._matched[0].header)[0]:
            return
        image, image_time = self._images[key]
        detection, detection_time = self._detections[key]
        if time.monotonic() - image_time <= SENSOR_TIMEOUT:
            self._matched = (image, image_time, detection, detection_time)

    def sample(self):
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now + YOLO_SAMPLE_PERIOD
        self.count += 1
        row = dict.fromkeys(self._frame_writer.fieldnames, "")
        row.update(sample=self.count, wall_time_kst=wall_time(), elapsed_s=f"{now - self.started:.6f}", stream=self.stream)
        objects = ()
        if self._latest is None:
            row["detection_status"] = "no_camera"
        elif now - self._latest[1] > SENSOR_TIMEOUT:
            row["detection_status"] = "camera_stale"
        else:
            image, image_time = self._latest
            detection = None
            key = frame_key(image.header)
            if self._matched is not None:
                matched, received, candidate, detected = self._matched
                matched_key = frame_key(matched.header)
                if (now - received <= SENSOR_TIMEOUT and matched_key[1] == key[1]
                        and 0 <= key[0] - matched_key[0] <= round(SENSOR_TIMEOUT * 1e9)):
                    image, image_time, detection = matched, received, candidate
                    row["detection_minus_camera_receive_ms"] = f"{(detected - received) * 1000:.3f}"
            key = frame_key(image.header)
            row.update(camera_stamp_ns=key[0], frame_id=key[1], camera_age_ms=f"{(now - image_time) * 1000:.3f}")
            if detection is not None:
                objects = tuple(decoded_objects(detection.detections, image.width, image.height))
                row.update(detection_stamp_ns=frame_key(detection.header)[0], received_detections=len(detection.detections), saved_detections=len(objects))
                row["detection_status"] = "received" if detection.detections else "received_empty"
                counts = Counter(obj.class_name for obj in objects)
                row.update({name: counts[name] for name in CLASS_NAMES})
            else:
                row["detection_status"] = "missing"
            raw = to_bgr(image)
            annotated = raw.copy()
            for obj in objects:
                x1, y1, x2, y2 = obj.box
                cv2.rectangle(annotated, (round(x1), round(y1)), (round(x2), round(y2)), (0, 180, 255), 1)
                cv2.putText(annotated, f"{obj.class_name} {obj.score:.2f}", (round(x1), max(14, round(y1) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 180, 255), 1, cv2.LINE_AA)
            cv2.putText(annotated, f"sample={self.count} YOLO={row['detection_status']} objects={len(objects)}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)
            filename = f"{self.count:06d}_{key[0]}.png"
            for name, frame in (("raw", raw), ("annotated", annotated)):
                path = self.output / name / filename
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"이미지 저장 실패: {path}")
                row[f"{name}_image"] = f"{name}/{filename}"
            for obj in objects:
                x1, y1, x2, y2 = obj.box
                self._object_writer.writerow(dict(sample=self.count, camera_stamp_ns=key[0], frame_id=key[1], class_id=obj.class_id, class_name=obj.class_name, confidence=obj.score, x1=x1, y1=y1, x2=x2, y2=y2))
        self._frame_writer.writerow(row)
        self._frames_file.flush()
        self._objects_file.flush()
        self._log(f"sample={self.count}; elapsed_s={row['elapsed_s']}; status={row['detection_status']}; objects={row['saved_detections']}; image={row['raw_image']}")

    def destroy_node(self):
        for stream in (self._frames_file, self._objects_file, self._log_file):
            stream.close()
        return super().destroy_node()


def main():
    rclpy.init(domain_id=configured_domain_id())
    node = YoloRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
