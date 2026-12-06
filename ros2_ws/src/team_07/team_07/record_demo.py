import os
from datetime import datetime
from pathlib import Path

from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosbag2_py import Recorder, RecordOptions, StorageOptions

from .settings import DEMO_RECORDER_NODE_NAME, configured_domain_id

OUTPUT_ROOT = Path("datasets/driving_demos")
DEMO_TOPICS = (
    "/camera/image_raw",
    "/camera/camera_info",
    "/odom",
    "/imu/data",
    "/ultrasonic/front",
    "/ultrasonic/rear",
    "/ultrasonic/left",
    "/ultrasonic/right",
    "/cmd_ackermann",
)


def main():
    os.environ["ROS_DOMAIN_ID"] = str(configured_domain_id())
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = OUTPUT_ROOT.resolve() / f"{timestamp}_{os.getpid()}"
    storage = StorageOptions(
        uri=str(output),
        storage_id="sqlite3",
        max_cache_size=100 * 1024 * 1024,
    )
    options = RecordOptions()
    options.topics = list(DEMO_TOPICS)
    options.topic_qos_profile_overrides = {
        "/camera/image_raw": QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE),
    }
    print(f"시범 주행 저장 경로 {output}", flush=True)
    recorder = Recorder()
    try:
        recorder.record(storage, options, DEMO_RECORDER_NODE_NAME)
    except KeyboardInterrupt:
        pass
