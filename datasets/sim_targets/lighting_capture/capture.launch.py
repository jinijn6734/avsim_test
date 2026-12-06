from pathlib import Path
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    script = Path(__file__).resolve().with_name("record.py")
    return LaunchDescription([
        DeclareLaunchArgument("plan", description="같은 시드에서 저장한 공식 시나리오 결과 파일"),
        DeclareLaunchArgument("output", description="이 수집만을 위한 출력 디렉터리"),
        DeclareLaunchArgument("finish_m", description="촬영할 마지막 경로 거리(m)"),
        DeclareLaunchArgument("split", choices=["train", "val", "test"]),
        ExecuteProcess(cmd=[sys.executable, str(script), LaunchConfiguration("plan"), LaunchConfiguration("output"),
                            LaunchConfiguration("finish_m"), LaunchConfiguration("split")], output="screen"),
    ])
