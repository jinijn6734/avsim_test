import json
import math
import os
import time

import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, Imu, Range
from std_msgs.msg import String

from .control import SchoolZone, SignalApproach, ramp, target_speed
from .road_vision import inspect_road, processing_view
from .route import SENSOR_TIMEOUT, CampusRoute
from .settings import CAMERA_IMAGE_TOPIC, CRUISE_SPEED, MAX_STEERING, NODE_NAME, YOLO_DETECTION_TOPIC
from .yolo_scene import CameraFrame, YoloFrames, frame_key

CAMERA_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)


def to_bgr(msg):
    rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
    rgb = rows[:, :msg.width * 3].reshape(msg.height, msg.width, 3)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class Driver(Node):
    def __init__(self, *, motion_type=CampusRoute):
        from yolo_msgs.msg import DetectionArray

        super().__init__(NODE_NAME)
        self.cruise = float(self.declare_parameter("speed", CRUISE_SPEED).value)
        if not 0 < self.cruise <= 6:
            raise ValueError("speed must be between 0 and 6 m/s")
        self.route = motion_type(self)
        self.signal = SignalApproach()
        self.school_zone = SchoolZone()
        self.yolo_frames = YoloFrames()
        self.view = None
        self.camera_image = None
        self.image_time = -math.inf
        self.display = bool(os.environ.get("DISPLAY"))
        self.command_steering = 0.0
        cv2.setNumThreads(1)
        self.camera_k = None
        self.front_range = math.inf
        self.command_speed = 0.0
        self.command = self.create_publisher(AckermannDrive, "/cmd_ackermann", 1)
        self.state_output = self.create_publisher(String, "/team/route_state", 1)
        self.traffic_state_output = self.create_publisher(String, "/team/traffic_state", 1)
        self.create_subscription(Image, CAMERA_IMAGE_TOPIC, self.on_image, CAMERA_QOS)
        self.create_subscription(DetectionArray, YOLO_DETECTION_TOPIC, self.on_detections, CAMERA_QOS)
        self.create_subscription(CameraInfo, "/camera/camera_info", self.on_info, CAMERA_QOS)
        self.create_subscription(Odometry, "/odom", self.route.on_odom, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu/data", self.route.on_imu, qos_profile_sensor_data)
        self.create_subscription(Range, "/ultrasonic/front", self.on_range, qos_profile_sensor_data)
        self.create_timer(0.05, self.tick)
        self.get_logger().info(f"YOLO 위치 검출 {YOLO_DETECTION_TOPIC}, 신호색·노면 판독 OpenCV")
        self.get_logger().info(
            f"ROS domain {self.context.get_domain_id()}, 순항 {self.cruise} m/s"
        )

    def on_image(self, msg):
        now = time.monotonic()
        image = to_bgr(msg)
        key = frame_key(msg.header)
        if self.yolo_frames.starts_new_stream(key):
            self._reset_observations()
        previous = self.view if now - self.image_time <= SENSOR_TIMEOUT else None
        self.view = inspect_road(image, self.camera_k, stamp_ns=key[0], previous=previous)
        self.image_time = now
        self.camera_image = image
        progress = self.route.progress_m if self.route.state == "DRIVING" else None
        frame = CameraFrame(key, now, image, self.view, self.camera_k, progress)
        self._observe_detection(self.yolo_frames.add_image(frame))

    def on_detections(self, msg):
        self._observe_detection(self.yolo_frames.add_detections(msg, time.monotonic()))

    def _observe_detection(self, match):
        if match is None or self.route.state != "DRIVING":
            return
        scene, fresh_sequence = match
        progress = scene.frame.progress_m
        if progress is None:
            return
        self.signal.observe(scene.view, progress, fresh_sequence)
        self.school_zone.observe(scene.school_sign, scene.view.red_pavement, scene.view.crosswalk,
                                 progress, fresh_sequence)

    def _reset_observations(self):
        self.yolo_frames.clear()
        self.signal = SignalApproach()
        self.school_zone = SchoolZone()
        self.view = self.camera_image = None
        self.image_time = -math.inf

    def _show_processing(self, image, view):
        frame = processing_view(image, view, self.command_speed, self.command_steering, self.signal.waiting)
        cv2.imshow("team_07 | main | camera and processing", frame)
        cv2.waitKey(1)

    def on_info(self, msg):
        self.camera_k = np.array(msg.k).reshape(3, 3)

    def on_range(self, msg):
        self.front_range = msg.range if math.isfinite(msg.range) else math.inf

    def decide(self):
        now = time.monotonic()
        if now - self.image_time > SENSOR_TIMEOUT:
            self.view = None
        if self.view is None or not self.view.lane_valid:
            return 0.0, 0.0
        if self.yolo_frames.current(now) is None:
            return 0.0, 0.0
        steering = self.view.correction
        speed = target_speed(self.cruise, math.tan(steering) / 2.5)
        speed = self.school_zone.limit_speed(speed)
        speed = self.signal.limit_speed(speed, self.route.speed, self.route.progress_m)
        return speed, steering

    def tick(self):
        previous_state = self.route.state
        state = self.route.update()
        if state == "SETTLING" and previous_state != "SETTLING":
            self._reset_observations()
        speed, steering = self.decide() if state == "DRIVING" else (0.0, 0.0)
        self.command_speed = ramp(self.command_speed, max(0.0, float(speed)))
        steering = float(np.clip(steering, -MAX_STEERING, MAX_STEERING))
        self.command_steering = steering
        self.command.publish(AckermannDrive(speed=float(self.command_speed), steering_angle=steering))
        status = self.route.status()
        status.update(command_speed=round(self.command_speed, 2))
        now = time.monotonic()
        scene = self.yolo_frames.current(now)
        if self.display:
            if scene is not None:
                self._show_processing(scene.frame.image, scene.view)
            elif self.view is not None and now - self.image_time <= SENSOR_TIMEOUT:
                self._show_processing(self.camera_image, self.view)
        self.traffic_state_output.publish(String(data=scene.view.signal if scene is not None else "unknown"))
        self.state_output.publish(String(data=json.dumps(status)))


def main():
    rclpy.init()
    node = Driver()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            for _ in range(3):
                node.command.publish(AckermannDrive())
        if node.display:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
