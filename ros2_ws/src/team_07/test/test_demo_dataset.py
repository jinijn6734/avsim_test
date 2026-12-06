import numpy as np
import rosbag2_py
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image, Imu, Range

from team_07.demo_dataset import ObservationBuffer, iter_demo_samples
from team_07.policy_action import action_values, predict_command


def test_bag_keeps_only_prior_actions_in_observations(tmp_path):
    path = tmp_path / "demo"
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    topics = {
        "/camera/image_raw": "sensor_msgs/msg/Image",
        "/odom": "nav_msgs/msg/Odometry",
        "/imu/data": "sensor_msgs/msg/Imu",
        "/ultrasonic/front": "sensor_msgs/msg/Range",
        "/ultrasonic/left": "sensor_msgs/msg/Range",
        "/ultrasonic/right": "sensor_msgs/msg/Range",
        "/cmd_ackermann": "ackermann_msgs/msg/AckermannDrive",
    }
    for topic, ros_type in topics.items():
        writer.create_topic(rosbag2_py.TopicMetadata(name=topic, type=ros_type, serialization_format="cdr"))
    image = Image(height=1, width=1, encoding="rgb8", step=3, data=bytes([10, 20, 30]))
    odom = Odometry()
    odom.twist.twist.linear.x = 0.75
    imu = Imu()
    imu.orientation.w = 1.0
    drive = AckermannDrive(speed=1.0, steering_angle=0.1)
    stop = AckermannDrive()
    events = [
        (0, "/camera/image_raw", image),
        (0, "/odom", odom),
        (0, "/imu/data", imu),
        (0, "/ultrasonic/front", Range(min_range=0.05, max_range=4.0, range=4.0)),
        (0, "/ultrasonic/left", Range(min_range=0.05, max_range=4.0, range=1.25)),
        (0, "/ultrasonic/right", Range(min_range=0.05, max_range=4.0, range=4.5)),
        (10, "/cmd_ackermann", drive),
        (60, "/cmd_ackermann", stop),
        (60, "/cmd_ackermann", AckermannDrive(steering_angle=-0.1)),
        (900, "/cmd_ackermann", drive),
    ]
    for offset_ms, topic, message in events:
        writer.write(topic, serialize_message(message), 1_000_000_000 + offset_ms * 1_000_000)
    del writer

    first, second, same_time = list(iter_demo_samples(path))
    np.testing.assert_array_equal(first.observation.image_bgr[0, 0], [30, 20, 10])
    np.testing.assert_array_equal(first.observation.odom_velocity, [0.75, 0.0])
    assert not first.observation.previous_action_valid
    assert second.observation.previous_action_valid
    np.testing.assert_array_equal(second.observation.previous_action, action_values(drive))
    np.testing.assert_array_equal(same_time.observation.previous_action, action_values(drive))
    np.testing.assert_array_equal(first.action, action_values(drive))
    np.testing.assert_array_equal(second.action, action_values(stop))
    np.testing.assert_array_equal(first.observation.sonar_valid, [True, False, True, False])
    np.testing.assert_array_equal(first.observation.sonar_hit, [False, False, True, False])


def test_live_policy_outputs_follow_current_sensor_input():
    sensors = ObservationBuffer()
    now_ns = 1_000_000_000
    image = Image(height=1, width=1, encoding="rgb8", step=3, data=bytes(3))
    sensors.update("/camera/image_raw", image, now_ns)
    imu = Imu()
    imu.orientation.w = 1.0
    sensors.update("/imu/data", imu, now_ns)

    def policy(observation):
        return [observation.odom_velocity[0], 0.2]

    assert predict_command(policy, sensors, now_ns) == AckermannDrive()
    for velocity in (1.0, 2.0):
        now_ns += 1_000_000
        odom = Odometry()
        odom.twist.twist.linear.x = velocity
        sensors.update("/odom", odom, now_ns)
        command = predict_command(policy, sensors, now_ns)
        assert isinstance(command, AckermannDrive)
        np.testing.assert_allclose(action_values(command), [velocity, 0.2])
