import csv
import math
import sys
import time
from hashlib import blake2b
from json import loads
from pathlib import Path
import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from pilot import CapturePilot, CRUISE_SPEED, SIGNALS
APPROACH = 0.75
MIN_INTERVAL_NS = 350000000
WAIT_INTERVAL_NS = 1600000000
MOTION_STEP = 0.78
APPROACH_STEP = 0.43
HEADING_STEP = math.radians(3.5)
KINDS = ('late_crosser', 'crosswalk_waiter', 'jaywalker', 'unsignalized_crossing', 'occluded_child', 'lead_vehicle', 'stopped_obstacle', 'school_start')

def green_lamp(bgr):
    (x1, x2, y1, y2) = (150, 490, 5, 215)
    (hue, sat, val) = cv2.split(cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV))
    bright = (hue >= 45) & (hue <= 96) & (sat >= 142) & (val >= 178)
    (_, _, stats, _) = cv2.connectedComponentsWithStats(bright.astype(np.uint8))
    for (x, y, w, h, area) in stats[1:]:
        if 6 <= area <= 450 and 3 <= w <= 25 and (3 <= h <= 24) and (max(w, h) <= 2.1 * min(w, h)):
            around = val[max(y - 3, 0):min(y + h + 4, len(val)), max(x - 2 * w, 0):min(x + w + 3, val.shape[1])]
            if around.size and np.mean(around < 90) >= 0.18:
                return True
    return False

class LightingCapture(CapturePilot):

    def __init__(self, folder, plan, finish, split, writer, stream):
        super().__init__(folder, plan, finish, writer, stream)
        self.split = split
        self.last_frame = None
        self.signals = [s for s in SIGNALS if s < finish + 5]
        self.signal_index = 0
        self.released = False
        self.last_green = 0.0
        self.last_hold = None
        self.digests = {}
        self.capture_context = [(f'signal_{i + 1}', s, 7.0) for (i, s) in enumerate(SIGNALS)]
        for e in plan['events']:
            k = e['kind']
            self.capture_context.append((KINDS[k], e['s'], max(6, e['length']) if k == 5 else 8.0))
            if k == 7:
                self.capture_context.append(('school_end', e['s'] + e['length'], 5.0))
        print(f'wide seed={self.seed} split={split} end={finish:.1f}m cruise={CRUISE_SPEED} approach={APPROACH}', flush=True)

    def phase(self, s):
        nearby = [(abs(a - s), p, a) for (p, a, after) in self.capture_context if -after <= a - s <= 32]
        if not nearby:
            return ('road', None)
        (_, label, anchor) = min(nearby)
        return (label, anchor)

    def signal_speed(self, progress, speed):
        if self.signal_index >= len(self.signals):
            return speed
        line = self.signals[self.signal_index]
        if self.released and progress >= line + 4:
            self.signal_index += 1
            self.released = False
            self.last_green = 0.0
            return speed
        gap = line - progress
        if gap > 14 or self.released:
            return speed
        if gap > 3.35:
            return min(speed, APPROACH)
        manual = self.folder / 'release-signal.txt'
        manually_released = manual.exists() and manual.read_text().strip() == str(self.signal_index + 1)
        if time.monotonic() - self.last_green < 0.82 or manually_released:
            self.released = True
            print(f'SIGNAL_PASS index={self.signal_index + 1} estimate={progress:.2f} manual={manually_released}', flush=True)
            return min(speed, APPROACH)
        if self.last_hold != self.signal_index:
            print(f'SIGNAL_WAIT index={self.signal_index + 1} estimate={progress:.2f}', flush=True)
            self.last_hold = self.signal_index
        return 0.0

    def goal_speed(self, progress, error):
        target = super().goal_speed(progress, error)
        (label, _) = self.phase(progress)
        if label != 'road':
            target = min(target, APPROACH)
        return self.signal_speed(progress, target)

    def on_camera(self, msg):
        bgr = super().on_camera(msg)
        if bgr is None:
            return
        s = float(self.distances[self.index])
        (label, anchor) = self.phase(s)
        if self.signal_index < len(self.signals) and (not self.released) and (-4 <= self.signals[self.signal_index] - s <= 13) and green_lamp(bgr):
            self.last_green = time.monotonic()
        timestamp = msg.header.stamp
        stamp = timestamp.sec * 1000000000 + timestamp.nanosec
        if self.last_frame is not None:
            (previous, previous_position, previous_yaw) = self.last_frame
            dt = stamp - previous
            moved = float(np.linalg.norm(self.pose - previous_position)) >= (MOTION_STEP if label == 'road' else APPROACH_STEP)
            turned = abs(math.remainder(self.yaw - previous_yaw, math.tau)) >= HEADING_STEP
            active_wait = label != 'road' and dt >= WAIT_INTERVAL_NS
            if dt < MIN_INTERVAL_NS or not (moved or turned or active_wait):
                return
        digest = blake2b(bgr, digest_size=16).digest()
        files = self.digests.setdefault(digest, [])
        if any((np.array_equal(cv2.imread(str(path)), bgr) for path in files)):
            return
        self.saved['all'] += 1
        name = f"{self.saved['all']:06d}_{s:07.2f}m.png"
        target = self.folder / 'raw' / name
        if not cv2.imwrite(str(target), bgr):
            raise OSError(f'Cannot save camera frame {target}')
        files.append(target)
        self.last_frame = (stamp, self.pose.copy(), self.yaw)
        review = 'pending'
        (north, west) = self.position + self.bias
        self.writer.writerow((f'raw/{name}', self.seed, self.split, review, label, None if anchor is None else round(anchor, 3), round(s, 3), timestamp.sec, timestamp.nanosec, round(self.pose[0], 4), round(self.pose[1], 4), round(self.yaw, 6), round(-math.degrees(self.yaw) % 360, 3), round(north, 4), round(west, 4), round(self.speed, 3), self.plan['harshLighting'], self.plan['sidewalkCrowd']))
        self.stream.flush()

def main():
    cv2.setNumThreads(1)
    (plan_path, folder_path, finish, split) = sys.argv[1:5]
    folder = Path(folder_path)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'raw').mkdir()
    plan = loads(Path(plan_path).read_text())['plan']
    rclpy.init()
    with (folder / 'raw-index.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(('file', 'seed', 'split', 'review_candidate', 'phase_hint', 'anchor_s_m', 'estimated_s_m', 'header_sec', 'header_nanosec', 'odom_x_m', 'odom_y_m', 'imu_yaw_rad', 'heading_deg_clockwise_from_north', 'north_m', 'west_m', 'speed_mps', 'low_sun', 'sidewalk_crowd'))
        node = LightingCapture(folder, plan, float(finish), split, writer, stream)
        try:
            while node.running and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.1)
        except KeyboardInterrupt:
            pass
        finally:
            if rclpy.ok():
                node.publisher.publish(AckermannDrive())
            node.destroy_node()
            rclpy.try_shutdown()
if __name__ == '__main__':
    main()
