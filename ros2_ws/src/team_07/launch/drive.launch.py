import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import SetEnvironmentVariable
from launch_ros.actions import Node

from team_07.settings import NODE_NAME, ROS_DOMAIN_ID, YOLO_MODEL_FILENAME
from team_07.yolo_launch import record_yolo_node, ros_detector_node


def generate_launch_description():
    weights = Path(get_package_share_directory("team_07")) / "models" / YOLO_MODEL_FILENAME
    timestamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S_%f_KST")
    output = Path("artifacts/yolo_sim_tests").resolve() / timestamp
    output.mkdir(parents=True)
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", os.environ.get("ROS_DOMAIN_ID", str(ROS_DOMAIN_ID))),
        SetEnvironmentVariable("ROS_LOG_DIR", str(output / "ros_logs")),
        ros_detector_node(weights),
        Node(package="team_07", executable="driver", name=NODE_NAME, output="screen"),
        record_yolo_node(weights, output),
    ])
