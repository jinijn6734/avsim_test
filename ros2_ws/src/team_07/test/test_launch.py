import csv
import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import pytest
import rclpy
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu
from std_msgs.msg import String
from std_srvs.srv import Trigger

from team_07.driver import CAMERA_QOS
from team_07.settings import NODE_NAME, YOLO_MODEL_FILENAME


def test_installed_launch_receives_sensors_and_publishes_commands(tmp_path, monkeypatch):
    recording = Path(__file__).resolve().parents[4] / "datasets/sim_frames/20261125_140217_150689"
    paths = [recording / "000031.png", recording / "000001.png"]
    if not all(path.is_file() for path in paths):
        pytest.skip("차선이 보이는 출발 신호의 저장 영상이 필요합니다")

    def camera_message(path):
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        return Image(height=480, width=640, encoding="rgb8", step=1920, data=rgb.tobytes())

    red, green = map(camera_message, paths)
    monkeypatch.setenv("ROS_DOMAIN_ID", "37")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.chdir(tmp_path)
    rclpy.init()
    assert rclpy.get_default_context().get_domain_id() == 37
    node = rclpy.create_node("team_07_interface_test")
    commands = []
    states = []
    signals = []
    command_times = []
    signal_times = []
    image_times = {}

    def on_command(msg):
        commands.append(msg)
        command_times.append((time.monotonic(), msg.speed))

    def on_signal(msg):
        signals.append(msg.data)
        signal_times.append((time.monotonic(), msg.data))

    node.create_subscription(AckermannDrive, "/cmd_ackermann", on_command, 10)
    node.create_subscription(String, "/team/route_state", states.append, 1)
    node.create_subscription(String, "/team/traffic_state", on_signal, 10)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    camera = node.create_publisher(Image, "/camera/image_raw", qos)
    odometry = node.create_publisher(Odometry, "/odom", 1)
    attitude = node.create_publisher(Imu, "/imu/data", 1)

    def reset(request, response):
        response.success = True
        return response

    node.create_service(Trigger, "/reset_simulation", reset)
    odom = Odometry()
    odom.header.frame_id = "odom"
    odom.child_frame_id = "base_link"
    odom.pose.pose.orientation.w = 1.0
    imu = Imu()
    imu.orientation.w = 1.0
    process = subprocess.Popen(
        ["ros2", "launch", "team_07", "drive.launch.py"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
    )
    def feed(seconds, image, done):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not done():
            if image is not None:
                image.header.stamp = node.get_clock().now().to_msg()
                image.header.frame_id = "camera_link"
                image_times.setdefault(id(image), time.monotonic())
                camera.publish(image)
            odometry.publish(odom)
            attitude.publish(imu)
            next_frame = time.monotonic() + 0.05
            while time.monotonic() < next_frame:
                rclpy.spin_once(node, timeout_sec=0.005)
            assert process.poll() is None

    def saved_samples():
        files = list((tmp_path / "artifacts/yolo_sim_tests").glob("*/frames.csv"))
        if not files:
            return []
        with files[0].open(newline="", encoding="utf-8") as stream:
            return [row for row in csv.DictReader(stream) if row["raw_image"]]

    try:
        feed(120, red, lambda: "red" in signals and any('"DRIVING"' in msg.data for msg in states))
        assert any('"DRIVING"' in msg.data for msg in states)
        assert "red" in signals
        feed(0.3, red, lambda: False)
        assert commands and all(command.speed == 0.0 for command in commands)
        feed(3, green, lambda: any(command.speed > 0 for command in commands))
        assert any(command.speed > 0 for command in commands), (
            len(commands), states[-1:], node.get_node_names(),
        )
        assert "green" in signals
        feed(11, green, lambda: len(saved_samples()) >= 2)
        samples = saved_samples()
        assert len(samples) >= 2
        assert float(samples[1]["elapsed_s"]) - float(samples[0]["elapsed_s"]) >= 0.9
        run = next((tmp_path / "artifacts/yolo_sim_tests").iterdir())
        for row in samples:
            assert cv2.imread(str(run / row["raw_image"])).shape == (480, 640, 3)
            assert cv2.imread(str(run / row["annotated_image"])).shape == (480, 640, 3)
            if row["detection_status"].startswith("received"):
                assert row["camera_stamp_ns"] == row["detection_stamp_ns"]
        assert YOLO_MODEL_FILENAME in (run / "model.csv").read_text()
        assert "traffic_light" in (run / "detections.csv").read_text()
        assert (run / "session.log").is_file()
        green_start = image_times[id(green)]
        green_signal = next(stamp for stamp, color in signal_times if color == "green")
        moving_command = next(stamp for stamp, speed in command_times if speed > 0)
        print(f"green_publish_to_signal_ms={(green_signal - green_start) * 1000:.3f}")
        print(f"green_publish_to_moving_command_ms={(moving_command - green_start) * 1000:.3f}")
        assert all(abs(command.steering_angle) <= 0.6 for command in commands)
        publishers = node.get_publishers_info_by_topic("/cmd_ackermann")
        assert len(publishers) == 1
        assert publishers[0].node_name == NODE_NAME
        subscriptions = node.get_subscriptions_info_by_topic("/camera/image_raw")
        driver_camera = [entry for entry in subscriptions if entry.node_name == NODE_NAME]
        assert len(driver_camera) == 1
        assert driver_camera[0].qos_profile.reliability == ReliabilityPolicy.RELIABLE
        assert CAMERA_QOS.depth == 1
        feed(0.8, None, lambda: False)
        assert commands[-1].speed == 0.0
        assert signals[-1] == "unknown"
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            output, _ = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
        node.destroy_node()
        rclpy.shutdown()
        print(output)
    assert "ModuleNotFoundError" not in output
