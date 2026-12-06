import csv
import os
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import rclpy
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, Range
from yolo_msgs.msg import Detection, DetectionArray

from team_07.driver import CAMERA_QOS
from team_07.settings import DATASET_PILOT_NODE_NAME

PROJECT = Path(__file__).resolve().parents[4]


@pytest.fixture
def collection_module(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "datasets/sim_targets"))
    import automatic_pilot
    return automatic_pilot


def test_automatic_collection_requires_a_single_event_enabled_simulator(tmp_path, collection_module):
    with pytest.raises(RuntimeError, match="새 판"):
        collection_module.event_simulator_arguments(tmp_path)
    process = tmp_path / "123"
    process.mkdir()
    (process / "cmdline").write_bytes(b"/project/AvSim\0-force-glcore\0-scenarioOff\0")
    with pytest.raises(RuntimeError, match="no-scenario"):
        collection_module.event_simulator_arguments(tmp_path)
    (process / "cmdline").write_bytes(b"/project/AvSim\0-force-glcore\0")
    assert collection_module.event_simulator_arguments(tmp_path) == ["/project/AvSim", "-force-glcore"]


def test_data_pilot_restarts_on_green_at_lane_gap_and_waits_for_obstacle_clearance(tmp_path, collection_module, monkeypatch):
    path = PROJECT / "artifacts/yolo_sim_tests/20261130_194721_477892_KST/raw/000009_1796035682924999952.png"
    if not path.is_file():
        pytest.skip("문제 장면의 저장 원본이 필요합니다")
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    clock = [100.0]
    monkeypatch.setattr(collection_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    rclpy.init(args=[], domain_id=41)
    node = collection_module.AutomaticDatasetPilot(tmp_path)
    try:
        node.pose = np.zeros(2)
        node.yaw = node.tangent(0)
        node.range = 4.0
        node.odom_time = node.imu_time = node.range_time = clock[0]
        for index in range(2):
            clock[0] = 100 + index * 0.05
            image = Image(height=480, width=640, encoding="rgb8", step=1920, data=rgb.tobytes())
            image.header.frame_id = "camera_link"
            image.header.stamp.sec = 1
            image.header.stamp.nanosec = index * 50_000_000
            obj = Detection(class_id=3, class_name="traffic_light", score=0.9)
            obj.bbox.center.position.x = 326.5
            obj.bbox.center.position.y = 108.0
            obj.bbox.size.x = 45.0
            obj.bbox.size.y = 20.0
            node.on_camera(image)
            node.on_detections(DetectionArray(header=image.header, detections=[obj]))
            assert not node.view.lane_valid
            if index == 0:
                assert node.goal_speed(0, 0) == 0.0
        assert not node.signal.waiting
        assert node.goal_speed(0, 0) > 0.0
        node.range = 2.9
        assert node.goal_speed(0, 0) == 0.0 and node.reason == "OBSTACLE_WAIT"
        node.range = 3.3
        assert node.goal_speed(0, 0) == 0.0
        node.range = 4.0
        assert node.goal_speed(0, 0) > 0.0
        clock[0] += 0.5
        assert node.goal_speed(0, 0) == 0.0 and node.reason == "WAIT_SENSOR"
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def recorded_final_scene(sample, progress):
    from team_07.road_vision import inspect_road
    from team_07.signal_state import forward_signal

    root = PROJECT / "datasets/autonomous_yolo/20261130_212214_030365_KST"
    if not (root / "frames.csv").is_file():
        pytest.skip("마지막 교차로의 실제 주행 기록이 필요합니다")
    with (root / "frames.csv").open() as stream:
        frame = next(row for row in csv.DictReader(stream) if row["sample"] == str(sample))
    with (root / "detections.csv").open() as stream:
        objects = [row for row in csv.DictReader(stream) if row["sample"] == str(sample)]
    image = cv2.imread(str(root / frame["raw_image"]))
    boxes = [[*[float(row[key]) for key in ("x1", "y1", "x2", "y2", "confidence")], int(row["class_id"])] for row in objects]
    signal, lamp = forward_signal(image, boxes, (3,), 320)
    view = inspect_road(image, detection=(signal, lamp))
    return SimpleNamespace(frame=SimpleNamespace(progress_m=progress), view=view, school_sign=False)


@pytest.fixture
def final_signal_pilot(tmp_path, collection_module, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(collection_module, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    rclpy.init(args=[], domain_id=43)
    node = collection_module.AutomaticDatasetPilot(tmp_path)
    node.pose = np.zeros(2)
    node.range = 4.0
    node.camera_time = node.odom_time = node.imu_time = node.range_time = clock[0]
    node.signal.start_gate = node.signal.waiting = False
    try:
        yield node, clock
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_final_signal_green_pass_does_not_latch_a_side_signal(final_signal_pilot):
    node, clock = final_signal_pilot
    node.signal.line_at = 2825.0
    for sample, progress, color in ((994, 2827.0, "green"), (995, 2832.75, "red"), (999, 2843.25, "unknown")):
        scene = recorded_final_scene(sample, progress)
        assert scene.view.signal == color
        node.index = int(np.searchsorted(node.distances, progress))
        node.position = node.points[node.index].copy()
        node.yaw = node.tangent(progress)
        node.frames = SimpleNamespace(current=lambda now: scene)
        node._observe((scene, True))
        assert not node.signal.waiting
        if color == "green":
            node.signal.line_at = 2844.0
        clock[0] += 0.05
    assert node.goal_speed(2843.25, 0.0) > 0.0
    assert node.final_signal_passed
    node.range = 2.9
    assert node.goal_speed(2843.25, 0.0) == 0.0


def test_final_signal_red_before_passing_still_stops(final_signal_pilot, collection_module):
    node, _ = final_signal_pilot
    progress = collection_module.SIGNALS[-1] - 2.0
    scene = recorded_final_scene(995, progress)
    assert scene.view.signal == "red"
    node.index = int(np.searchsorted(node.distances, progress))
    node.position = node.points[node.index].copy()
    node.yaw = node.tangent(progress)
    node.frames = SimpleNamespace(current=lambda now: scene)
    node.signal.line_at = progress + 0.5
    node._observe((scene, True))
    assert node.signal.waiting
    assert not node.final_signal_passed
    assert node.goal_speed(progress, 0.0) == 0.0


def test_final_signal_pass_memory_does_not_apply_to_earlier_intersections(final_signal_pilot):
    node, _ = final_signal_pilot
    node.signal.line_at = 99.0
    node._observe((recorded_final_scene(994, 100.0), True))
    assert not node.final_signal_passed
    node.signal.line_at = 102.5
    node._observe((recorded_final_scene(995, 102.0), True))
    assert node.signal.waiting
    assert not node.final_signal_passed


@pytest.mark.parametrize("moving", (False, True))
def test_collection_ends_after_360_seconds_without_odom_motion(tmp_path, collection_module, monkeypatch, moving):
    from lighting_capture import pilot

    started = 1000.0
    clock = [started]
    timer = SimpleNamespace(monotonic=lambda: clock[0])
    monkeypatch.setattr(collection_module, "time", timer)
    monkeypatch.setattr(pilot, "time", timer)
    rclpy.init(args=[], domain_id=47)
    node = collection_module.AutomaticDatasetPilot(tmp_path)
    monkeypatch.setattr(node, "count_publishers", lambda topic: 1)
    try:
        odom = Odometry()
        node.on_odom(odom)
        clock[0] = started + 359.9
        odom.pose.pose.position.x = 0.5 if moving else 0.1
        node.on_odom(odom)
        node.tick()
        assert node.running
        clock[0] = started + 360.0
        node.tick()
        assert node.running == moving
        if moving:
            assert node.last_motion == started + 359.9
            clock[0] = started + 720.0
            node.tick()
        assert not node.running
        assert node.status == "NO_MOTION"
        with (tmp_path / "drive.csv").open() as stream:
            assert list(csv.DictReader(stream))[-1]["state"] == "NO_MOTION"
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def test_collection_launch_uses_the_batch_round_directory(tmp_path, collection_module, monkeypatch):
    import importlib.util
    from launch import LaunchContext
    from launch.utilities import perform_substitutions

    spec = importlib.util.spec_from_file_location("collection_launch", PROJECT / "datasets/sim_targets/automatic_collect.launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "event_simulator_arguments", lambda: ["AvSim", "-scenarioSeed", "123"])
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "ros_logs"))
    context = LaunchContext()
    context.launch_configurations["output_dir"] = str(tmp_path)
    actions = module.launch_collection(context)
    command = [perform_substitutions(context, part) for part in actions[-1].cmd]
    assert command[:3] == ["/usr/bin/python3", str(PROJECT / "datasets/sim_targets/automatic_pilot.py"), str(tmp_path)]
    with (tmp_path / "collection.csv").open() as stream:
        metadata = dict(csv.reader(stream))
    assert metadata["simulator_command"] == "AvSim -scenarioSeed 123"
    assert metadata["mission_plan_input"] == "none"


def test_automatic_collection_launch_records_and_controls_a_single_pilot(tmp_path, monkeypatch):
    recording = PROJECT / "artifacts/yolo_sim_tests/20261130_194721_477892_KST/raw"
    paths = [recording / "000007_1796035672796000004.png", recording / "000009_1796035682924999952.png"]
    if not all(path.is_file() for path in paths):
        pytest.skip("실제 정지 장면의 빨강·초록 원본이 필요합니다")
    messages = []
    for path in paths:
        pixels = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        image = Image(height=480, width=640, encoding="rgb8", step=1920, data=pixels.tobytes())
        image.header.frame_id = "camera_link"
        messages.append(image)
    monkeypatch.setenv("ROS_DOMAIN_ID", "42")
    monkeypatch.setenv("ROS_LOG_DIR", str(tmp_path / "ros_logs"))
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.chdir(tmp_path)
    rclpy.init(args=[])
    node = rclpy.create_node("automatic_collection_test")
    commands = []
    node.create_subscription(AckermannDrive, "/cmd_ackermann", commands.append, 10)
    camera_pub = node.create_publisher(Image, "/camera/image_raw", CAMERA_QOS)
    odom_pub = node.create_publisher(Odometry, "/odom", 1)
    imu_pub = node.create_publisher(Imu, "/imu/data", 1)
    range_pub = node.create_publisher(Range, "/ultrasonic/front", 1)
    odom = Odometry()
    odom.pose.pose.orientation.w = 1.0
    imu = Imu()
    imu.orientation.z = np.sin(2.06 / 2)
    imu.orientation.w = np.cos(2.06 / 2)
    front = Range(range=4.0)
    launcher = PROJECT / "datasets/sim_targets/automatic_collect.launch.py"
    program = "\n".join((
        "import importlib.util",
        "from launch import LaunchService",
        f"spec = importlib.util.spec_from_file_location('capture_launch', {str(launcher)!r})",
        "module = importlib.util.module_from_spec(spec)",
        "spec.loader.exec_module(module)",
        "module.event_simulator_arguments = lambda: ['synthetic_ros_test_input']",
        "service = LaunchService()",
        "service.include_launch_description(module.generate_launch_description())",
        "raise SystemExit(service.run())",
    ))
    process = subprocess.Popen(["/usr/bin/python3", "-c", program], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)

    def feed(seconds, image, done):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not done():
            if image is not None:
                image.header.stamp = node.get_clock().now().to_msg()
                camera_pub.publish(image)
            odom_pub.publish(odom)
            imu_pub.publish(imu)
            range_pub.publish(front)
            until = time.monotonic() + 0.05
            while time.monotonic() < until:
                rclpy.spin_once(node, timeout_sec=0.005)
            assert process.poll() is None

    try:
        feed(15, messages[0], lambda: False)
        assert commands and all(command.speed == 0 for command in commands)
        feed(5, messages[1], lambda: any(command.speed > 0 for command in commands))
        assert any(command.speed > 0 for command in commands)
        front.range = 2.9
        feed(0.6, messages[1], lambda: False)
        assert commands[-1].speed == 0
        front.range = 4.0
        start = len(commands)
        feed(3, messages[1], lambda: any(command.speed > 0 for command in commands[start:]))
        assert any(command.speed > 0 for command in commands[start:])
        feed(0.6, None, lambda: False)
        assert commands[-1].speed == 0
        publishers = node.get_publishers_info_by_topic("/cmd_ackermann")
        assert len(publishers) == 1 and publishers[0].node_name == DATASET_PILOT_NODE_NAME
        run = next((tmp_path / "datasets/autonomous_yolo").iterdir())
        with (run / "frames.csv").open(newline="") as stream:
            rows = [row for row in csv.DictReader(stream) if row["raw_image"]]
        assert len(rows) >= 3
        intervals = np.diff([float(row["elapsed_s"]) for row in rows])
        assert min(intervals) >= 0.9 and max(intervals) < 1.5
        assert any(row["detection_status"] == "received" for row in rows)
        assert (run / "drive.csv").is_file()
        assert "synthetic_ros_test_input" in (run / "collection.csv").read_text()
        print("PASS: red stop; green restart with lane gap; obstacle stop and clear restart; stale camera stop; one command publisher; 1s images")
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
