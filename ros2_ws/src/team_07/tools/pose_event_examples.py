"""같은 docs 이미지 9장에 YOLO26s-pose를 적용한다."""

import detect_event_examples as runner

runner.MODEL = runner.PACKAGE / "models/yolo26s-pose.pt"
runner.OUTPUT = runner.PACKAGE / "detection_results/yolo26s-pose-events"
runner.TASK = "pose"

if __name__ == "__main__":
    runner.main()
