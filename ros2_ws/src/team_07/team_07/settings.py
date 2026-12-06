import os


NODE_NAME = "team_07_driver"
TELEOP_NODE_NAME = "team_07_teleop_keys"
RECORDER_NODE_NAME = "team_07_frame_recorder"
DEMO_RECORDER_NODE_NAME = "team_07_demo_recorder"
YOLO_RECORDER_NODE_NAME = "team_07_yolo_recorder"
DATASET_PILOT_NODE_NAME = "team_07_dataset_pilot"
ROS_DOMAIN_ID = 7
CRUISE_SPEED = 5.0
MAX_STEERING = 0.60
CAMERA_IMAGE_TOPIC = "/camera/image_raw"
YOLO_NAMESPACE = "yolo"
YOLO_CAMERA = "cam0"
YOLO_DETECTION_TOPIC = f"/{YOLO_NAMESPACE}/{YOLO_CAMERA}/detections"
YOLO_MODEL_FILENAME = "event_signal_5class_m001.onnx"
YOLO_IOU = 0.7
YOLO_SAMPLE_PERIOD = 1.0


def configured_domain_id():
    return int(os.environ.get("ROS_DOMAIN_ID") or ROS_DOMAIN_ID)
