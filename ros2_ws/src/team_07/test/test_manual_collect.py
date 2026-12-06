import csv
import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import rclpy
from sensor_msgs.msg import Image
from yolo_msgs.msg import DetectionArray

from team_07.driver import CAMERA_QOS
from team_07.settings import NODE_NAME, YOLO_DETECTION_TOPIC


def test_manual_collection_records_camera_without_autonomous_commands(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[4] / "datasets/sim_frames/20261125_140217_150689/000001.png"
    rgb = cv2.cvtColor(cv2.imread(str(source)), cv2.COLOR_BGR2RGB)
    image = Image(height=480, width=640, encoding="rgb8", step=1920, data=rgb.tobytes())
    image.header.frame_id = "camera_link"
    monkeypatch.setenv("ROS_DOMAIN_ID", "39")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "ros_logs"))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.chdir(tmp_path)
    rclpy.init()
    node = rclpy.create_node("manual_collection_test")
    publisher = node.create_publisher(Image, "/camera/image_raw", CAMERA_QOS)
    detections = []
    node.create_subscription(DetectionArray, YOLO_DETECTION_TOPIC, detections.append, CAMERA_QOS)
    process = subprocess.Popen(
        ["ros2", "launch", "team_07", "manual_collect.launch.py"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    root = tmp_path / "datasets/manual_yolo"

    def samples():
        paths = list(root.glob("*/frames.csv"))
        if not paths:
            return []
        with paths[0].open(newline="", encoding="utf-8") as stream:
            return [row for row in csv.DictReader(stream) if row["raw_image"]]

    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            current = samples()
            if len(current) >= 2 and any(row["detection_status"] == "received" for row in current):
                break
            image.header.stamp = node.get_clock().now().to_msg()
            publisher.publish(image)
            next_frame = time.monotonic() + 0.05
            while time.monotonic() < next_frame:
                rclpy.spin_once(node, timeout_sec=0.005)
            assert process.poll() is None
        rows = samples()
        assert len(rows) >= 2 and detections
        assert not node.get_publishers_info_by_topic("/cmd_ackermann")
        assert NODE_NAME not in node.get_node_names()
        assert float(rows[1]["elapsed_s"]) - float(rows[0]["elapsed_s"]) >= 0.9
        run = next(root.iterdir())
        for row in rows:
            assert cv2.imread(str(run / row["raw_image"])).shape == (480, 640, 3)
            assert cv2.imread(str(run / row["annotated_image"])).shape == (480, 640, 3)
        assert any(row["detection_status"] == "received" and row["camera_stamp_ns"] == row["detection_stamp_ns"] for row in rows)
        assert "traffic_light" in (run / "detections.csv").read_text()
        assert (run / "model.csv").is_file() and (run / "session.log").is_file()
        print(f"manual_collection_output={run}")
        print("autonomous_driver=absent; cmd_ackermann_publishers=0")
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            output, _ = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        node.destroy_node()
        rclpy.try_shutdown()
        print(output)
