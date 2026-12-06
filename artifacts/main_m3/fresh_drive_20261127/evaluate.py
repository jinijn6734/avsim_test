import argparse
import csv
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import Image


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "ros2_ws/src/team_07"))

from team_07.signal_state import forward_signal, is_near_signal, signal_roi


def evaluate(bag_file, reference, output):
    with reference.open(encoding="utf-8", newline="") as stream:
        rows = {int(row["raw_index"]): row for row in csv.DictReader(stream)}
    if not rows:
        raise ValueError("원본 프레임에 대응하는 육안 주석이 필요합니다.")
    uri = bag_file.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection, output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("raw_index", "bag_message_id", "header_ns", "signal", "visual_reference",
                         "x1", "y1", "x2", "y2", "roi_eligible", "forward_selected", "forward_state"))
        query = ("SELECT m.id, m.data FROM messages m JOIN topics t ON t.id=m.topic_id "
                 "WHERE t.name='/camera/image_raw' AND t.type='sensor_msgs/msg/Image' ORDER BY m.id")
        count = 0
        for count, (message_id, data) in enumerate(connection.execute(query), 1):
            row = rows[count]
            msg = deserialize_message(data, Image)
            stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            if int(row["bag_message_id"]) != message_id or int(row["header_ns"]) != stamp:
                raise ValueError(f"원본 메시지 ID 또는 카메라 시각이 다릅니다 {count}")
            if msg.encoding != "rgb8" or msg.step < msg.width * 3:
                raise ValueError(f"지원되지 않는 카메라 원본 형식 {count}")
            rgb = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)
            frame = cv2.cvtColor(rgb[:, :msg.width * 3].reshape(msg.height, msg.width, 3), cv2.COLOR_RGB2BGR)
            annotated = row["state"]
            if annotated == "no_head":
                xyxy = ("", "", "", "")
                detected = []
                eligible = False
            else:
                if annotated not in ("red", "yellow", "green", "unreadable"):
                    raise ValueError(f"지원되지 않는 육안 판독값 {annotated}")
                xyxy = tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2"))
                x1, y1, x2, y2 = xyxy
                if not (0 <= x1 < x2 <= msg.width and 0 <= y1 < y2 <= msg.height):
                    raise ValueError(f"원본 영상 밖의 상자 {count} {xyxy}")
                detected = [(*xyxy, 1.0, 3)]
                eligible = is_near_signal(xyxy, msg.width, msg.height, signal_roi(msg.width, msg.height, msg.width / 2))
            state, selected = forward_signal(frame, detected, [3], msg.width / 2)
            writer.writerow((count, message_id, stamp, row["signal"], annotated, *xyxy, int(eligible),
                             int(selected is not None), state))
        if count != len(rows):
            raise ValueError(f"육안 주석 수 {len(rows)}와 카메라 메시지 수 {count}가 다릅니다")


def main():
    parser = argparse.ArgumentParser(description="새 주행의 모든 카메라 메시지와 고정한 육안 정답을 대조합니다.")
    parser.add_argument("--bag-file", required=True, type=Path)
    parser.add_argument("--reference", type=Path, default=HERE / "raw_reference.csv")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    evaluate(args.bag_file, args.reference, args.output)


if __name__ == "__main__":
    main()
