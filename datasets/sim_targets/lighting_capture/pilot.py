import csv
import math
import time
from pathlib import Path
import cv2
import numpy as np
from ackermann_msgs.msg import AckermannDrive
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, Range
from team_07.lane_vision import detect_lane
from team_07.route import quaternion_yaw
SIGNALS = (4.0, 51.5, 299.5, 764.48, 1744.48, 2829.96)
CRUISE_SPEED = 1.35
SCAN_STEP = 0.25
CAMERA_HEIGHT = 1.2
CAMERA_FORWARD = 1.4
CAMERA_PITCH = math.radians(5)
FOCAL = 320.0

def course():
    src = Path(__file__).resolve().parents[1] / 'reference_course.csv'
    rows = list(csv.DictReader(src.open()))

    def point(row):
        return [float(row['north_m']), float(row['west_m'])]
    spawn = np.array(next((point(row) for row in rows if row['kind'] == 'spawn')))
    pts = np.array([point(row) for row in rows if row['kind'] == 'course'])
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    s = np.arange(0, distances[-1], SCAN_STEP)
    samples = np.column_stack([np.interp(s, distances, pts[:, i]) for i in range(2)])
    return (spawn, s, samples)

def camera_ground_lane(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    (points, _) = detect_lane(hsv, FOCAL, FOCAL, 320.0, 240.0)
    if len(points) < 9:
        return None
    (left, row, right) = np.asarray(points).T
    yn = (row - 240) / FOCAL
    pitch_sine = math.sin(CAMERA_PITCH)
    pitch_cosine = math.cos(CAMERA_PITCH)
    scale = CAMERA_HEIGHT / (pitch_sine + pitch_cosine * yn)
    depth = CAMERA_FORWARD + scale * (pitch_cosine - pitch_sine * yn)
    lateral = (320 - (left + right) / 2) * scale / FOCAL
    relevant = (depth >= 3.25) & (depth < 11.0)
    if np.count_nonzero(relevant) < 8:
        return None
    (depth, lateral) = (depth[relevant], lateral[relevant])
    if np.ptp(depth) < 2.1:
        return None
    (slope, offset) = np.polyfit(depth, lateral, 1)
    if np.median(np.abs(lateral - offset - slope * depth)) > 0.18 or abs(offset) > 1.8:
        return None
    ys = row[relevant]
    yellow = hsv[ys, left[relevant]]
    strong_yellow = np.mean((yellow[:, 0] >= 17) & (yellow[:, 0] <= 39) & (yellow[:, 1] >= 70)) > 0.45
    if not strong_yellow:
        return None
    return (float(offset), float(slope))

class CapturePilot(Node):

    def __init__(self, folder, plan, finish, writer, stream):
        super().__init__('avsim_lighting_capture')
        self.folder = folder
        self.seed = plan['seed']
        self.plan = plan
        self.finish = finish
        self.writer = writer
        self.stream = stream
        (self.spawn, self.distances, self.points) = course()
        self.position = self.spawn.copy()
        self.bias = np.zeros(2)
        self.index = 0
        self.pose = None
        self.previous_yaw = None
        self.yaw = None
        self.speed = 0.0
        self.range = 4.0
        self.range_time = 0.0
        self.odom_time = self.imu_time = self.camera_time = 0.0
        self.last_plot = 0.0
        self.last_preview = 0.0
        self.last_lane = 0.0
        self.last_status = 0.0
        self.last_motion = 0.0
        self.saved = {'all': 0}
        self.command_speed = 0.0
        self.status = 'WAIT'
        self.running = True
        self.hold = False
        self.obstacle_stops = {}
        self.cleared_obstacles = set()
        self.started = time.monotonic()
        self.publisher = self.create_publisher(AckermannDrive, '/cmd_ackermann', 1)
        small = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        images = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(Odometry, '/odom', self.on_odom, small)
        self.create_subscription(Imu, '/imu/data', self.on_imu, small)
        self.create_subscription(Range, '/ultrasonic/front', self.on_range, small)
        self.create_subscription(Image, '/camera/image_raw', self.on_camera, images)
        self.create_timer(0.05, self.tick)

    def on_odom(self, message):
        self.odom_time = time.monotonic()
        pos = message.pose.pose.position
        self.speed = message.twist.twist.linear.x
        vec = np.array([pos.x, pos.y])
        if self.pose is not None and self.yaw is not None and (self.previous_yaw is not None):
            ds = float(np.linalg.norm(vec - self.pose))
            if ds < 3.0:
                turn = math.remainder(self.yaw - self.previous_yaw, math.tau)
                heading = self.previous_yaw + turn / 2.0
                self.position += math.copysign(ds, self.speed) * np.array([math.cos(heading), math.sin(heading)])
                self.position += 1.25 * np.array([math.cos(self.yaw) - math.cos(self.previous_yaw), math.sin(self.yaw) - math.sin(self.previous_yaw)])
        self.pose = vec
        self.previous_yaw = self.yaw

    def on_imu(self, message):
        yaw = quaternion_yaw(message.orientation)
        if yaw is not None:
            self.yaw = yaw
            self.imu_time = time.monotonic()

    def on_range(self, message):
        if math.isfinite(message.range):
            self.range = message.range
            self.range_time = time.monotonic()

    def nearest(self):
        point = self.position + self.bias
        idx0 = max(0, self.index - 32)
        idx1 = min(len(self.points), self.index + 68)
        nearest = idx0 + int(np.argmin(np.linalg.norm(self.points[idx0:idx1] - point, axis=1)))
        self.index = max(self.index - 1, nearest)
        return point

    def tangent(self, s):
        a = self.points[int(np.clip((s - 0.9) / SCAN_STEP, 0, len(self.points) - 1))]
        b = self.points[int(np.clip((s + 0.9) / SCAN_STEP, 0, len(self.points) - 1))]
        d = b - a
        return math.atan2(d[1], d[0])

    def correct_lateral(self, bgr, progress):
        if self.yaw is None or progress < 6:
            return
        heading = self.tangent(progress)
        if max((abs(math.remainder(self.tangent(progress + d) - heading, math.tau)) for d in (-4, 5, 12))) > 0.13:
            return
        if any((abs(progress - s) < 15 for s in SIGNALS)):
            return
        measurement = camera_ground_lane(bgr)
        if measurement is None:
            return
        (visual_offset, slope) = measurement
        if abs(math.remainder(self.yaw + math.atan(slope) - heading, math.tau)) > 0.21:
            return
        normal = np.array([-math.sin(heading), math.cos(heading)])
        lateral = float(np.dot(self.points[self.index] - self.position - self.bias, normal))
        correction = float(np.clip((lateral - visual_offset) * 0.32, -0.22, 0.22))
        self.bias += normal * correction
        self.last_lane = time.monotonic()

    def on_camera(self, message):
        now = time.monotonic()
        self.camera_time = now
        if message.encoding != 'rgb8' or (message.width, message.height) != (640, 480) or message.step < 3 * message.width:
            return
        if self.yaw is None or self.pose is None:
            return
        raw = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)[:, :3 * message.width]
        bgr = cv2.cvtColor(raw.reshape(message.height, message.width, 3), cv2.COLOR_RGB2BGR)
        progress = float(self.distances[self.index])
        if now - self.last_plot >= 0.35:
            self.correct_lateral(bgr, progress)
            self.last_plot = now
        if now - self.last_preview >= 1.5:
            target = self.folder / 'preview-pending.png'
            if cv2.imwrite(str(target), bgr):
                target.replace(self.folder / 'preview.png')
            self.last_preview = now
        return bgr

    def goal_speed(self, progress, error):
        if progress >= self.finish:
            return 0.0
        now = time.monotonic()
        for event in self.plan['events']:
            s = event['s']
            if event['kind'] != 6 or s in self.cleared_obstacles or (not -2 < s - progress <= 12):
                continue
            if abs(self.speed) < 0.15:
                self.obstacle_stops.setdefault(s, now)
            if now - self.obstacle_stops.get(s, now) < event['duration'] + 8:
                return 0.0
            self.cleared_obstacles.add(s)
        desired = CRUISE_SPEED
        if time.monotonic() - self.range_time < 0.8 and self.range < 3.92:
            desired = min(desired, max(0.0, (self.range - 1.7) * 1.1))
        return desired

    def pilot(self, point):
        s = float(self.distances[self.index])
        lookahead = 3.4 + max(self.speed, 0) * 0.24
        aim = self.points[min(len(self.points) - 1, self.index + round(lookahead / SCAN_STEP))]
        heading = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        rear = point - 1.25 * heading
        delta = aim - rear
        lateral = heading[0] * delta[1] - heading[1] * delta[0]
        angle = math.atan2(5.0 * lateral, max(float(np.dot(delta, delta)), 0.1))
        return min(0.6, max(-0.6, angle))

    def tick(self):
        now = time.monotonic()
        has_pose = self.pose is not None and self.yaw is not None and (now - min(self.camera_time, self.odom_time, self.imu_time) < 2.25)
        error = math.nan
        steering = target = 0.0
        if self.count_publishers('/cmd_ackermann') != 1:
            self.status = 'PUBLISHER_CONFLICT'
            self.running = False
        elif has_pose and now - self.started > 1.1:
            point = self.nearest()
            error = float(np.linalg.norm(self.points[self.index] - point))
            progress = float(self.distances[self.index])
            self.status = 'DRIVE'
            if error > 4.2:
                self.status = 'OFF_ROUTE'
                self.running = False
            elif progress >= self.finish and abs(self.speed) < 0.2:
                self.status = 'DONE'
                self.running = False
            elif not (self.folder / 'hold').exists():
                steering = self.pilot(point)
                target = self.goal_speed(progress, error)
            else:
                self.status = 'HOLD'
        else:
            self.status = 'WAIT_SENSOR'
        self.command_speed = min(target, self.command_speed + 0.15)
        self.publisher.publish(AckermannDrive(speed=self.command_speed, steering_angle=steering))
        progress = float(self.distances[self.index])
        if now - self.last_status >= 2 or not self.running:
            line = f'{self.status} s={progress:.1f} v={self.speed:.2f} err={error:.2f} range={self.range:.2f} target={self.command_speed:.2f} steer={steering:.3f} pos={self.position.round(2)} bias={self.bias.round(2)} saved={self.saved}'
            print(line, flush=True)
            with (self.folder / 'drive.log').open('a', encoding='utf-8') as log:
                log.write(line + '\n')
            self.last_status = now
