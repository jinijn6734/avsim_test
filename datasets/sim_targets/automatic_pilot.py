import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from sensor_msgs.msg import CameraInfo
from yolo_msgs.msg import DetectionArray

from lighting_capture.pilot import CapturePilot, SIGNALS
from team_07.control import SchoolZone, SignalApproach, target_speed
from team_07.driver import CAMERA_QOS, to_bgr
from team_07.road_vision import inspect_road
from team_07.route import SENSOR_TIMEOUT
from team_07.settings import YOLO_DETECTION_TOPIC
from team_07.yolo_scene import CameraFrame, YoloFrames, frame_key

CRUISE_SPEED = 3.0
OBSTACLE_STOP = 3.0
OBSTACLE_RELEASE = 3.5
MAX_SECONDS = 1400.0
FINAL_SIGNAL_APPROACH = 15.0
NO_MOTION_SECONDS = 360.0
MOTION_DISTANCE = 0.5


def event_simulator_arguments(process_directory=Path("/proc")):
    players = []
    for directory in process_directory.iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            arguments = (directory / "cmdline").read_bytes().decode(errors="replace").rstrip("\0").split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if arguments and Path(arguments[0]).name == "AvSim":
            players.append(arguments)
    if len(players) != 1:
        raise RuntimeError("터미널 1에서 ./scripts/run-sim.sh로 미션이 있는 새 판 하나를 시작하세요")
    if "-scenarioOff" in players[0]:
        raise RuntimeError("이벤트 수집에는 --no-scenario를 사용할 수 없습니다. ./scripts/run-sim.sh로 새 판을 시작하세요")
    return players[0]


class AutomaticDatasetPilot(CapturePilot):
    def __init__(self, folder):
        super().__init__(folder, {"seed": None, "events": []}, math.inf, None, None)
        self.finish = float(self.distances[-1])
        self.frames = YoloFrames()
        self.signal = SignalApproach()
        self.final_signal_passed = False
        self.zone = SchoolZone()
        self.view = None
        self.camera_k = None
        self.obstacle_waiting = False
        self.reason = "WAIT_SENSOR"
        self.last_drive_record = -math.inf
        self.motion_anchor = None
        self.last_motion = self.started
        self.drive_file = (folder / "drive.csv").open("x", newline="", encoding="utf-8")
        self.drive_writer = csv.writer(self.drive_file)
        self.drive_writer.writerow(("elapsed_s", "state", "reason", "estimated_s_m", "speed_mps", "command_speed_mps", "front_range_m", "signal", "signal_waiting", "lane_valid", "position_error_m"))
        self.create_subscription(DetectionArray, YOLO_DETECTION_TOPIC, self.on_detections, CAMERA_QOS)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, CAMERA_QOS)
        self.get_logger().info("데이터 수집 전용 코스 추종. 미션 위치·순서는 읽지 않으며 제출용 주행 정책과 구분합니다.")

    def on_odom(self, msg):
        super().on_odom(msg)
        if self.motion_anchor is None:
            self.motion_anchor = self.pose.copy()
        elif np.linalg.norm(self.pose - self.motion_anchor) >= MOTION_DISTANCE:
            self.motion_anchor = self.pose.copy()
            self.last_motion = self.odom_time

    def on_info(self, msg):
        self.camera_k = np.asarray(msg.k).reshape(3, 3)

    def on_camera(self, msg):
        if msg.encoding != "rgb8" or (msg.width, msg.height) != (640, 480) or msg.step < 3 * msg.width:
            return
        now = time.monotonic()
        self.camera_time = now
        image = to_bgr(msg)
        key = frame_key(msg.header)
        if self.frames.starts_new_stream(key):
            self.frames.clear()
            self.signal = SignalApproach()
            self.final_signal_passed = False
            self.zone = SchoolZone()
            self.view = None
        if self.pose is not None and self.yaw is not None and now - self.last_plot >= 0.35:
            self.correct_lateral(image, float(self.distances[self.index]))
            self.last_plot = now
        previous = self.view
        self.view = inspect_road(image, self.camera_k, stamp_ns=key[0], previous=previous)
        frame = CameraFrame(key, now, image, self.view, self.camera_k, float(self.distances[self.index]))
        self._observe(self.frames.add_image(frame))

    def on_detections(self, msg):
        self._observe(self.frames.add_detections(msg, time.monotonic()))

    def _observe(self, match):
        if match is None:
            return
        scene, fresh = match
        progress = scene.frame.progress_m
        if not self.final_signal_passed:
            observed_line = self.signal.line_at
            self.signal.observe(scene.view, progress, fresh)
            passed_line = observed_line is not None and progress >= observed_line
            if (progress >= SIGNALS[-1] - FINAL_SIGNAL_APPROACH
                    and (passed_line or progress >= SIGNALS[-1])
                    and scene.view.signal == "green" and not self.signal.waiting):
                self.final_signal_passed = True
                self.get_logger().info("마지막 신호 초록 통과 확인. 이후 도착 구간의 측면 신호로 재대기하지 않습니다.")
        self.zone.observe(scene.school_sign, scene.view.red_pavement, scene.view.crosswalk, progress, fresh)

    def goal_speed(self, progress, error):
        now = time.monotonic()
        if now - min(self.camera_time, self.odom_time, self.imu_time, self.range_time) > SENSOR_TIMEOUT:
            self.reason = "WAIT_SENSOR"
            return 0.0
        if self.frames.current(now) is None:
            self.reason = "WAIT_DETECTION"
            return 0.0
        self.obstacle_waiting = (self.range < OBSTACLE_RELEASE if self.obstacle_waiting else self.range <= OBSTACLE_STOP)
        if self.obstacle_waiting:
            self.reason = "OBSTACLE_WAIT"
            return 0.0
        steering = self.pilot(self.position + self.bias)
        target = target_speed(CRUISE_SPEED, math.tan(steering) / 2.5, self.finish - progress)
        target = self.zone.limit_speed(target)
        target = self.signal.limit_speed(target, self.speed, progress)
        self.reason = "SIGNAL_WAIT" if target == 0.0 and self.signal.waiting else "DRIVE"
        return target

    def tick(self):
        super().tick()
        now = time.monotonic()
        progress = float(self.distances[self.index])
        if self.running and now - self.last_motion >= NO_MOTION_SECONDS:
            self.status = "NO_MOTION"
            self.running = False
            self.get_logger().warning(f"{NO_MOTION_SECONDS:.0f}초 동안 odom 위치 변화가 {MOTION_DISTANCE} m 미만이어서 현재 수집 주행을 종료합니다.")
        elif now - self.started >= MAX_SECONDS:
            self.status = "TIME_LIMIT"
            self.running = False
        elif self.finish - progress < 1.5 and abs(self.speed) < 0.15:
            self.status = "DONE"
            self.running = False
        if not self.running:
            self.publisher.publish(AckermannDrive())
        if now - self.last_drive_record >= 1.0 or not self.running:
            scene = self.frames.current(now)
            self.drive_writer.writerow((f"{now - self.started:.3f}", self.status, self.reason, f"{progress:.3f}", f"{self.speed:.3f}", f"{self.command_speed:.3f}", f"{self.range:.3f}", scene.view.signal if scene else "unknown", self.signal.waiting, bool(self.view and self.view.lane_valid), error_distance(self)))
            self.drive_file.flush()
            self.last_drive_record = now

    def destroy_node(self):
        self.drive_file.close()
        return super().destroy_node()


def error_distance(node):
    return float(np.linalg.norm(node.points[node.index] - node.position - node.bias))


def main():
    folder = Path(sys.argv[1])
    rclpy.init()
    node = AutomaticDatasetPilot(folder)
    try:
        while rclpy.ok() and node.running:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publisher.publish(AckermannDrive())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
