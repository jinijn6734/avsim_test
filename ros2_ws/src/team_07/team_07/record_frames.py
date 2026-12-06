import time
from datetime import datetime
from pathlib import Path

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image

from .driver import CAMERA_QOS, to_bgr
from .settings import RECORDER_NODE_NAME, configured_domain_id

OUTPUT_ROOT = Path("datasets/sim_frames")
FRAME_PERIOD = 0.5


class FrameRecorder(Node):
    def __init__(self):
        super().__init__(RECORDER_NODE_NAME)
        self.output = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output.mkdir(parents=True)
        self.count = 0
        self.next_frame = 0.0
        self.create_subscription(Image, "/camera/image_raw", self.on_image, CAMERA_QOS)
        self.get_logger().info(f"전방 카메라 수신 대기 중. 저장 폴더 {self.output.resolve()}")

    def on_image(self, msg):
        now = time.monotonic()
        if now < self.next_frame:
            return
        path = self.output / f"{self.count + 1:06d}.png"
        if not cv2.imwrite(str(path), to_bgr(msg)):
            raise OSError(f"카메라 이미지 저장 실패: {path}")
        self.count += 1
        self.next_frame = now + FRAME_PERIOD
        if self.count == 1:
            self.get_logger().info(f"첫 이미지 저장 완료. {path.name} ({msg.width}×{msg.height})")


def main():
    rclpy.init(domain_id=configured_domain_id())
    node = FrameRecorder()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print(f"{node.count}장 저장. {node.output.resolve()}", flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
