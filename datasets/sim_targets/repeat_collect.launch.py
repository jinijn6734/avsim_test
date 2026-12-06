import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import ExecuteProcess, RegisterEventHandler, SetEnvironmentVariable, Shutdown
from launch.event_handlers import OnProcessExit

from team_07.settings import ROS_DOMAIN_ID


def generate_launch_description():
    process = ExecuteProcess(
        cmd=["/usr/bin/python3", "-u", str(Path(__file__).with_name("repeat_collection.py"))],
        output="screen",
        sigterm_timeout="35",
        sigkill_timeout="5",
    )
    return LaunchDescription([
        SetEnvironmentVariable("ROS_DOMAIN_ID", os.environ.get("ROS_DOMAIN_ID", str(ROS_DOMAIN_ID))),
        RegisterEventHandler(OnProcessExit(target_action=process, on_exit=[Shutdown(reason="반복 데이터 수집 종료")])),
        process,
    ])
