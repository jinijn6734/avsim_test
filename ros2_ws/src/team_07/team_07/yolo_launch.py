from launch_ros.actions import Node

from .image_preprocessing import IMAGE_SIZE
from .settings import CAMERA_IMAGE_TOPIC, YOLO_CAMERA, YOLO_IOU, YOLO_NAMESPACE, YOLO_RECORDER_NODE_NAME
from .signal_state import SIGNAL_CONFIDENCE


def ros_detector_node(weights):
    if not weights.is_file():
        raise FileNotFoundError(f"설치된 YOLO ONNX 모델을 찾을 수 없습니다: {weights}")
    return Node(
        package="yolo_ros",
        executable="yolo_node",
        name="yolo_node",
        namespace=YOLO_NAMESPACE,
        output="screen",
        parameters=[{
            "cameras": [YOLO_CAMERA],
            f"{YOLO_CAMERA}.rgb.topic": CAMERA_IMAGE_TOPIC,
            f"{YOLO_CAMERA}.rgb.reliability": 1,
            "plugins": ["detection", "debug"],
            "detection.plugin": "yolo_ros/DetectionPlugin",
            "detection.cameras": [YOLO_CAMERA],
            "detection.model.type": "detect",
            "detection.model.path": str(weights),
            "detection.model.repo": "",
            "detection.model.filename": "",
            "detection.provider": "cuda",
            "detection.device": "cuda:0",
            "detection.cuda.graph_enable": False,
            "detection.input.width": IMAGE_SIZE,
            "detection.input.height": IMAGE_SIZE,
            "detection.batch.max_size": 1,
            "detection.inference.threshold": SIGNAL_CONFIDENCE,
            "detection.inference.iou": YOLO_IOU,
            "debug.plugin": "yolo_ros/DebugPlugin",
            "debug.cameras": [YOLO_CAMERA],
        }],
    )



def record_yolo_node(weights, output):
    return Node(
        package="team_07", executable="record_yolo", name=YOLO_RECORDER_NODE_NAME,
        output="screen", parameters=[{"output_dir": str(output), "model_path": str(weights)}],
    )
