import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .driver import to_bgr
from .policy_action import action_values


IMAGE_TOPIC = "/camera/image_raw"
ODOM_TOPIC = "/odom"
IMU_TOPIC = "/imu/data"
ACTION_TOPIC = "/cmd_ackermann"
SONAR_DIRECTIONS = ("front", "rear", "left", "right")
SONAR_TOPICS = tuple(f"/ultrasonic/{direction}" for direction in SONAR_DIRECTIONS)

IMAGE_MAX_AGE_NS = 200_000_000
ODOM_MAX_AGE_NS = 150_000_000
IMU_MAX_AGE_NS = 100_000_000
SONAR_MAX_AGE_NS = 200_000_000
ACTION_MAX_AGE_NS = 500_000_000
MAX_GAP_NS = 500_000_000
SONAR_MAX_RANGE_M = 4.0

_TOPIC_TYPES = {
    IMAGE_TOPIC: "sensor_msgs/msg/Image",
    ODOM_TOPIC: "nav_msgs/msg/Odometry",
    IMU_TOPIC: "sensor_msgs/msg/Imu",
    ACTION_TOPIC: "ackermann_msgs/msg/AckermannDrive",
    **dict.fromkeys(SONAR_TOPICS, "sensor_msgs/msg/Range"),
}
_REQUIRED_TOPICS = {IMAGE_TOPIC, ODOM_TOPIC, IMU_TOPIC, ACTION_TOPIC}


@dataclass(frozen=True)
class Observation:
    image_bgr: np.ndarray
    image_age_s: float
    odom_velocity: np.ndarray
    odom_age_s: float
    imu_orientation_xyzw: np.ndarray
    imu_angular_velocity: np.ndarray
    imu_linear_acceleration: np.ndarray
    imu_age_s: float
    sonar_range_m: np.ndarray
    sonar_age_s: np.ndarray
    sonar_valid: np.ndarray
    sonar_hit: np.ndarray
    previous_action: np.ndarray
    previous_action_valid: bool


@dataclass(frozen=True)
class DemoSample:
    receipt_ns: int
    observation: Observation
    action: np.ndarray


def _image_bgr(message):
    if message.encoding != "rgb8" or message.width < 1 or message.height < 1:
        return None
    if message.step < message.width * 3 or len(message.data) != message.step * message.height:
        return None
    return to_bgr(message)


def _odom_velocity(message):
    twist = message.twist.twist
    values = np.array([twist.linear.x, twist.angular.z], dtype=np.float32)
    return values if np.isfinite(values).all() else None


def _imu_readings(message):
    if -1.0 in (
        message.orientation_covariance[0],
        message.angular_velocity_covariance[0],
        message.linear_acceleration_covariance[0],
    ):
        return None
    q = message.orientation
    norm = math.hypot(q.x, q.y, q.z, q.w)
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    angular = message.angular_velocity
    acceleration = message.linear_acceleration
    values = np.array(
        [
            q.x / norm, q.y / norm, q.z / norm, q.w / norm,
            angular.x, angular.y, angular.z,
            acceleration.x, acceleration.y, acceleration.z,
        ],
        dtype=np.float32,
    )
    return values if np.isfinite(values).all() else None


def _sonar_range(message):
    minimum, maximum, distance = message.min_range, message.max_range, message.range
    if 0.0 <= minimum < maximum <= SONAR_MAX_RANGE_M and minimum <= distance <= maximum:
        return distance, distance < maximum
    return None


_SENSOR_VALUES = {
    IMAGE_TOPIC: _image_bgr,
    ODOM_TOPIC: _odom_velocity,
    IMU_TOPIC: _imu_readings,
    **dict.fromkeys(SONAR_TOPICS, _sonar_range),
}


def _fresh_value(timed_value, receipt_ns, max_age_ns, min_age_ns=0):
    if timed_value is not None:
        time_ns, value = timed_value
        age_ns = receipt_ns - time_ns
        if value is not None and min_age_ns <= age_ns <= max_age_ns:
            return value, age_ns / 1_000_000_000
    return None, 0.0


class ObservationBuffer:
    def __init__(self):
        self._sensors = {}
        self._latest_action = None
        self._preceding_action = None
        self._last_receipt_ns = None

    def update(self, topic: str, message, receipt_ns: int) -> np.ndarray | None:
        if topic not in _TOPIC_TYPES:
            return None
        if self._last_receipt_ns is not None and not 0 <= receipt_ns - self._last_receipt_ns <= MAX_GAP_NS:
            self._sensors.clear()
            self._latest_action = None
            self._preceding_action = None
        self._last_receipt_ns = receipt_ns

        if topic == ACTION_TOPIC:
            if self._latest_action is None or self._latest_action[0] < receipt_ns:
                self._preceding_action = self._latest_action
            action = action_values(message)
            if not np.isfinite(action).all():
                action = None
            self._latest_action = receipt_ns, action
            return action

        self._sensors[topic] = receipt_ns, _SENSOR_VALUES[topic](message)
        return None

    def observation_at(self, receipt_ns: int) -> Observation | None:
        image, image_age = _fresh_value(self._sensors.get(IMAGE_TOPIC), receipt_ns, IMAGE_MAX_AGE_NS)
        odom, odom_age = _fresh_value(self._sensors.get(ODOM_TOPIC), receipt_ns, ODOM_MAX_AGE_NS)
        imu, imu_age = _fresh_value(self._sensors.get(IMU_TOPIC), receipt_ns, IMU_MAX_AGE_NS)
        if image is None or odom is None or imu is None:
            return None

        sonar_ranges = np.zeros(len(SONAR_TOPICS), dtype=np.float32)
        sonar_ages = np.zeros(len(SONAR_TOPICS), dtype=np.float32)
        sonar_valid = np.zeros(len(SONAR_TOPICS), dtype=np.bool_)
        sonar_hit = np.zeros(len(SONAR_TOPICS), dtype=np.bool_)
        for index, topic in enumerate(SONAR_TOPICS):
            reading, age = _fresh_value(self._sensors.get(topic), receipt_ns, SONAR_MAX_AGE_NS)
            if reading is not None:
                sonar_ranges[index], sonar_hit[index] = reading
                sonar_ages[index] = age
                sonar_valid[index] = True

        earlier_action = self._latest_action
        if earlier_action is not None and earlier_action[0] >= receipt_ns:
            earlier_action = self._preceding_action
        previous_action, _ = _fresh_value(earlier_action, receipt_ns, ACTION_MAX_AGE_NS, min_age_ns=1)
        previous_action_valid = previous_action is not None

        return Observation(
            image_bgr=image.copy(),
            image_age_s=image_age,
            odom_velocity=odom.copy(),
            odom_age_s=odom_age,
            imu_orientation_xyzw=imu[:4].copy(),
            imu_angular_velocity=imu[4:7].copy(),
            imu_linear_acceleration=imu[7:].copy(),
            imu_age_s=imu_age,
            sonar_range_m=sonar_ranges,
            sonar_age_s=sonar_ages,
            sonar_valid=sonar_valid,
            sonar_hit=sonar_hit,
            previous_action=previous_action.copy() if previous_action_valid else np.zeros(2, dtype=np.float32),
            previous_action_valid=previous_action_valid,
        )


def iter_demo_samples(path: str | Path) -> Iterator[DemoSample]:
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(Path(path).expanduser()), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions(),
    )
    message_types = {}
    for topic in reader.get_all_topics_and_types():
        expected_type = _TOPIC_TYPES.get(topic.name)
        if expected_type is not None:
            if topic.type != expected_type or topic.serialization_format != "cdr":
                raise ValueError(f"{topic.name} 토픽의 메시지 형식은 CDR {expected_type}이어야 합니다.")
            message_types[topic.name] = get_message(expected_type)
    missing_topics = _REQUIRED_TOPICS - message_types.keys()
    if missing_topics:
        raise ValueError(f"시범 주행 bag에 필수 토픽이 없습니다. {', '.join(sorted(missing_topics))}")
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(message_types)))

    buffer = ObservationBuffer()
    while reader.has_next():
        topic, payload, receipt_ns = reader.read_next()
        message = deserialize_message(payload, message_types[topic])
        action = buffer.update(topic, message, receipt_ns)
        if action is not None:
            observation = buffer.observation_at(receipt_ns)
            if observation is not None:
                yield DemoSample(receipt_ns, observation, action.copy())
