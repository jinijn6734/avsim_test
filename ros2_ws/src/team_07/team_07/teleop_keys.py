import os
import select
import sys
import termios
import tty

import rclpy
from ackermann_msgs.msg import AckermannDrive
from rclpy.signals import SignalHandlerOptions

from .settings import MAX_STEERING, TELEOP_NODE_NAME, configured_domain_id

SPEED_STEP = 0.5
STEERING_STEP = 0.1
MAX_SPEED = 5.0
PUBLISH_PERIOD = 0.05


def apply_key(command, key):
    if key == b"w":
        command.speed = min(MAX_SPEED, command.speed + SPEED_STEP)
    elif key == b"s":
        command.speed = max(-MAX_SPEED, command.speed - SPEED_STEP)
    elif key == b"a":
        command.steering_angle = min(MAX_STEERING, command.steering_angle + STEERING_STEP)
    elif key == b"d":
        command.steering_angle = max(-MAX_STEERING, command.steering_angle - STEERING_STEP)
    elif key == b" ":
        command.speed = 0.0
        command.steering_angle = 0.0
    else:
        return False
    return True


def main():
    if not sys.stdin.isatty():
        raise SystemExit("키보드를 입력할 터미널에서 ros2 run team_07 teleop_keys를 실행하세요.")
    keyboard = sys.stdin.fileno()
    original = termios.tcgetattr(keyboard)
    rclpy.init(domain_id=configured_domain_id(), signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(TELEOP_NODE_NAME)
    publisher = node.create_publisher(AckermannDrive, "/cmd_ackermann", 1)
    command = AckermannDrive()
    print("w/s 속도 +/− (0 아래는 후진), a/d 왼쪽/오른쪽 조향, Space 정지·조향 중앙, q 종료")
    print("키를 놓으면 현재 속도와 조향을 유지합니다.", flush=True)
    try:
        tty.setcbreak(keyboard, termios.TCSANOW)
        while rclpy.ok():
            if select.select([keyboard], [], [], PUBLISH_PERIOD)[0]:
                key = os.read(keyboard, 1)
                if key in (b"q", b""):
                    break
                if apply_key(command, key):
                    print(f"목표 속도 {command.speed:.1f} m/s, 조향 {command.steering_angle:+.1f} rad", flush=True)
            publisher.publish(command)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(keyboard, termios.TCSADRAIN, original)
        if rclpy.ok():
            publisher.publish(AckermannDrive())
        node.destroy_node()
        rclpy.try_shutdown()
