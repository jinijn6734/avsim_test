import csv
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
import rclpy
from sensor_msgs.msg import Image
from yolo_msgs.msg import Detection, DetectionArray

from team_07 import record_yolo


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(record_yolo, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    model = tmp_path / "model.onnx"
    model.write_bytes(b"metadata fixture")
    output = tmp_path / "recording"
    rclpy.init(args=["--ros-args", "-p", f"output_dir:={output}", "-p", f"model_path:={model}"], domain_id=38)
    node = record_yolo.YoloRecorder()
    try:
        yield node, clock, output
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def camera(stamp):
    msg = Image(height=48, width=64, encoding="rgb8", step=192, data=bytes((20, 40, 60)) * (48 * 64))
    msg.header.stamp.sec = stamp
    msg.header.frame_id = "camera_link"
    return msg


def detections(image, class_id=None):
    msg = DetectionArray(header=image.header)
    if class_id is not None:
        obj = Detection(class_id=class_id, class_name=record_yolo.CLASS_NAMES[class_id], score=0.8)
        obj.bbox.center.position.x = 24.0
        obj.bbox.center.position.y = 24.0
        obj.bbox.size.x = 12.0
        obj.bbox.size.y = 20.0
        msg.detections.append(obj)
    return msg


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_one_second_sampling_preserves_images_and_distinguishes_missing_results(recorder):
    node, clock, output = recorder
    image = camera(10)
    node.on_detections(detections(image))
    node.on_image(image)
    node.sample()
    clock[0] = 100.99
    image = camera(11)
    node.on_image(image)
    node.on_detections(detections(image, 0))
    node.sample()
    assert len(read_rows(output / "frames.csv")) == 1
    clock[0] = 101.0
    node.sample()
    clock[0] = 102.0
    node.on_image(camera(12))
    node.sample()
    clock[0] = 103.0
    node.sample()
    rows = read_rows(output / "frames.csv")
    assert [row["detection_status"] for row in rows] == ["received_empty", "received", "missing", "camera_stale"]
    assert [float(row["elapsed_s"]) for row in rows] == [0.0, 1.0, 2.0, 3.0]
    assert rows[1]["camera_stamp_ns"] == rows[1]["detection_stamp_ns"] == "11000000000"
    assert rows[1]["person"] == rows[1]["saved_detections"] == "1"
    assert rows[2]["detection_stamp_ns"] == rows[2]["saved_detections"] == ""
    assert rows[3]["raw_image"] == rows[3]["annotated_image"] == ""
    assert len(list((output / "raw").glob("*.png"))) == 3
    assert len(list((output / "annotated").glob("*.png"))) == 3
    for row in rows[:3]:
        raw = cv2.imread(str(output / row["raw_image"]))
        assert raw.shape == (48, 64, 3)
        assert raw[30, 30].tolist() == [60, 40, 20]
        assert cv2.imread(str(output / row["annotated_image"])) is not None
    objects = read_rows(output / "detections.csv")
    assert len(objects) == 1
    assert objects[0]["sample"] == "2" and objects[0]["class_name"] == "person"
    assert (output / "session.log").read_text().count("sample=") == 4


def test_recording_matches_headers_and_starts_new_stream_after_reset(recorder):
    node, clock, output = recorder
    image = camera(50)
    wrong = detections(camera(50), 1)
    wrong.header.frame_id = "other_camera"
    node.on_image(image)
    node.on_detections(wrong)
    node.sample()
    clock[0] = 101.0
    image = camera(1)
    node.on_image(image)
    node.on_detections(detections(image, 1))
    node.sample()
    rows = read_rows(output / "frames.csv")
    assert rows[0]["detection_status"] == "missing"
    assert rows[1]["detection_status"] == "received"
    assert rows[1]["stream"] == "1" and rows[1]["car"] == "1"
    assert rows[1]["camera_stamp_ns"] == rows[1]["detection_stamp_ns"] == "1000000000"
    assert "camera_stream_reset=1" in (output / "session.log").read_text()
