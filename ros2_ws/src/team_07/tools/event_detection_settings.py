from pathlib import Path


EVENT_DATA_FOLDER = Path("datasets/preprocessed/event_detection_80_5_15")
EVENT_TRAINING_DATA_FOLDER = Path("datasets/preprocessed/event_detection_7class_traffic_light_80_5_15")
EVENT_RUN_NAME = "yolo26s-7class-traffic-light-80-5-15"
EVENT_WEIGHTS_NAME = "event_signal_7class.pt"
EVENT_CLASSES = (
    "person",
    "car",
    "traffic_cone",
    "traffic_light",
    "crosswalk",
    "school_zone_start",
    "school_zone_end",
)
EVENT_5CLASS_DATA_FOLDER = Path("datasets/preprocessed/event_detection_5class_school_zone_sign_80_5_15")
EVENT_5CLASS_WEIGHTS_NAME = "event_signal_5class.pt"
EVENT_5CLASS_CLASSES = (
    "person",
    "car",
    "traffic_cone",
    "traffic_light",
    "school_zone_sign",
)
SIGNAL_COLOR_DATA_FOLDER = Path("datasets/preprocessed/event_detection_signal_color_80_5_15")
SIGNAL_COLOR_CLASSES = (
    "person",
    "car",
    "traffic_cone",
    "traffic_light_red",
    "traffic_light_yellow",
    "traffic_light_green",
    "crosswalk",
    "school_zone_start",
    "school_zone_end",
)
SIGNAL_COLOR_RUN_NAME = "yolo26s-7class-ver1"
