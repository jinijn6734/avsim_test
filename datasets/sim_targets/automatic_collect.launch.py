import csv
import os
import shlex
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction, RegisterEventHandler, SetEnvironmentVariable, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration

from team_07.settings import DATASET_PILOT_NODE_NAME, ROS_DOMAIN_ID, YOLO_MODEL_FILENAME
from team_07.yolo_launch import record_yolo_node, ros_detector_node

DATA = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA))
from automatic_pilot import event_simulator_arguments


def launch_collection(context):
    arguments = event_simulator_arguments()
    timestamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S_%f_KST")
    requested_output = LaunchConfiguration("output_dir").perform(context)
    output = Path(requested_output).resolve() if requested_output else Path("datasets/autonomous_yolo").resolve() / timestamp
    weights = Path(get_package_share_directory("team_07")) / "models" / YOLO_MODEL_FILENAME
    detector = ros_detector_node(weights)
    recorder = record_yolo_node(weights, output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "collection.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("setting", "value"))
        writer.writerows((("purpose", "dataset_collection_only"), ("events_enabled", True), ("simulator_command", shlex.join(arguments)), ("mission_plan_input", "none")))
    pilot = ExecuteProcess(
        cmd=["/usr/bin/python3", str(DATA / "automatic_pilot.py"), str(output), "--ros-args", "-r", f"__node:={DATASET_PILOT_NODE_NAME}"],
        output="screen",
    )
    return [
        SetEnvironmentVariable("ROS_DOMAIN_ID", os.environ.get("ROS_DOMAIN_ID", str(ROS_DOMAIN_ID))),
        SetEnvironmentVariable("ROS_LOG_DIR", str(output / "ros_logs")),
        RegisterEventHandler(OnProcessExit(target_action=detector, on_exit=[Shutdown(reason="수집 검출기 종료")])),
        RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[Shutdown(reason="수집 기록기 종료")])),
        RegisterEventHandler(OnProcessExit(target_action=pilot, on_exit=[Shutdown(reason="데이터 수집 주행 종료")])),
        detector,
        recorder,
        pilot,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("output_dir", default_value=""),
        OpaqueFunction(function=launch_collection),
    ])
