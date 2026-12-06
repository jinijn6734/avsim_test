import csv
import os
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from lifecycle_msgs.srv import GetState
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from yolo_msgs.msg import DetectionArray

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent


def main():
    os.environ['ROS_DOMAIN_ID'] = '47'
    os.environ['ROS_LOG_DIR'] = str(OUTPUT / 'ros_logs')
    os.environ.pop('DISPLAY', None)
    rclpy.init()
    node = rclpy.create_node('yolo_replay_comparison')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    camera = node.create_publisher(Image, '/camera/image_raw', qos)
    received, debug = {}, {}
    node.create_subscription(DetectionArray, '/yolo/cam0/detections',
                             lambda msg: received.update({msg.header.stamp.nanosec: (msg, time.perf_counter())}), 10)
    node.create_subscription(Image, '/yolo/cam0/debug_image',
                             lambda msg: debug.update({msg.header.stamp.nanosec: msg.header.frame_id}), qos)
    state = node.create_client(GetState, '/yolo/yolo_node/get_state')
    expected = {}
    with (OUTPUT / 'onnx_predictions.csv').open() as stream:
        for row in csv.DictReader(stream):
            expected.setdefault(int(row['frame']), []).append(np.array([float(row[k]) for k in ('x1','y1','x2','y2','score','class_id')]))
    log = (OUTPUT / 'ros_startup.log').open('w')
    process = subprocess.Popen(['ros2','launch','team_07','drive.launch.py'], stdout=log, stderr=subprocess.STDOUT)
    rows = []

    def wait_until(condition, seconds=15):
        deadline = time.monotonic() + seconds
        while not condition() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.01)
            if process.poll() is not None:
                raise RuntimeError('ROS launch 종료: ros_startup.log 확인')
        if not condition():
            raise TimeoutError('ROS 응답 시간 초과')

    try:
        wait_until(lambda: state.service_is_ready(), 60)
        request = state.call_async(GetState.Request())
        wait_until(request.done)
        print('lifecycle', request.result().current_state.label, flush=True)
        if request.result().current_state.label != 'active':
            raise ValueError('lifecycle inactive')
        wait_until(lambda: camera.get_subscription_count() >= 2)
        for path in sorted((OUTPUT / 'frames').glob('*.png')):
            index = int(path.stem)
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding='rgb8', step=rgb.shape[1]*3, data=rgb.tobytes())
            msg.header.frame_id = 'camera_link'
            msg.header.stamp.sec = 100
            msg.header.stamp.nanosec = index + 1
            started = time.perf_counter()
            camera.publish(msg)
            wait_until(lambda: index+1 in received and index+1 in debug)
            result, ended = received[index+1]
            if result.header != msg.header or debug[index+1] != msg.header.frame_id:
                raise ValueError('header mismatch')
            boxes = []
            for detection in result.detections:
                center, size = detection.bbox.center.position, detection.bbox.size
                boxes.append(np.array([center.x-size.x/2,center.y-size.y/2,center.x+size.x/2,center.y+size.y/2,detection.score,detection.class_id]))
                if detection.class_name != ('person','car','traffic_cone','traffic_light','school_zone_sign')[detection.class_id]:
                    raise ValueError('class metadata mismatch')
            remaining = list(range(len(boxes)))
            errors, scores = [], []
            for box in expected.get(index, []):
                candidates = [j for j in remaining if boxes[j][5] == box[5]]
                if not candidates:
                    continue
                best = min(candidates, key=lambda j: np.max(np.abs(boxes[j][:4]-box[:4])))
                error = float(np.max(np.abs(boxes[best][:4]-box[:4])))
                if error > 1:
                    continue
                remaining.remove(best)
                errors.append(error)
                scores.append(float(abs(boxes[best][4]-box[4])))
            row = dict(frame=index, expected=len(expected.get(index, [])), actual=len(boxes), matched=len(errors),
                       max_box_error_px=max(errors, default=0), max_conf_error=max(scores, default=0),
                       publish_to_detection_ms=(ended-started)*1000, header_match=True)
            rows.append(row)
            print(row, flush=True)
            if len(errors) != row['expected'] or row['actual'] != row['expected']:
                raise ValueError('ROS 결과 불일치')
        publishers = node.get_publishers_info_by_topic('/cmd_ackermann')
        print('command_publishers', [item.node_name for item in publishers], flush=True)
        if len(publishers) != 1:
            raise ValueError('명령 발행자 수 불일치')
        for entry in node.get_subscriptions_info_by_topic('/camera/image_raw'):
            print('camera_qos',entry.node_name,entry.qos_profile,flush=True)
        with (OUTPUT/'ros_comparison.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    finally:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        log.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
