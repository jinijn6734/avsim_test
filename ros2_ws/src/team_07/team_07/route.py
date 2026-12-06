import math
import time

from std_srvs.srv import Trigger

SETTLE = 2.0
RESET_ORIGIN_TOLERANCE = 3.0
SENSOR_TIMEOUT = 0.4


def quaternion_yaw(q):
    values = q.x, q.y, q.z, q.w
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm < 1e-8:
        return None
    x, y, z, w = (value / norm for value in values)
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class CampusRoute:
    def __init__(self, node):
        self.node = node
        self.reset = node.create_client(Trigger, "/reset_simulation")
        self.state = "WAIT_ODOM"
        self.odom_position = None
        self.odom_yaw = 0.0
        self.yaw = self.speed = 0.0
        self.odom_time = self.imu_time = -math.inf
        self.reset_future = None
        self.reset_time = None
        self.start_time = None
        self.progress_m = 0.0

    def on_odom(self, msg, now=None):
        p = msg.pose.pose.position
        yaw = quaternion_yaw(msg.pose.pose.orientation)
        speed = msg.twist.twist.linear.x
        if yaw is None or not all(math.isfinite(v) for v in (p.x, p.y, speed)):
            return
        if self.start_time is not None:
            previous_x, previous_y = self.odom_position
            turn = math.remainder(yaw - self.odom_yaw, math.tau)
            heading = self.odom_yaw + 0.5 * turn
            travel = (p.x - previous_x) * math.cos(heading) + (p.y - previous_y) * math.sin(heading)
            self.progress_m += max(0.0, travel)
        self.odom_position = p.x, p.y
        self.odom_yaw = yaw
        self.speed = speed
        self.odom_time = time.monotonic() if now is None else now

    def on_imu(self, msg, now=None):
        yaw = quaternion_yaw(msg.orientation)
        if yaw is None or msg.orientation_covariance[0] < 0:
            return
        self.yaw = yaw
        self.imu_time = time.monotonic() if now is None else now

    def update(self, now=None):
        now = time.monotonic() if now is None else now
        if self.state == "RESET_FAILED":
            return self.state
        if self.start_time is None:
            self.state = self._start(now)
        elif now - self.odom_time > SENSOR_TIMEOUT:
            self.state = "STALE_ODOM"
        elif now - self.imu_time > SENSOR_TIMEOUT:
            self.state = "STALE_IMU"
        else:
            self.state = "DRIVING"
        return self.state

    def _start(self, now):
        if self.odom_position is None or now - self.odom_time > SENSOR_TIMEOUT:
            return "WAIT_ODOM"
        if now - self.imu_time > SENSOR_TIMEOUT:
            return "WAIT_IMU"
        if self.reset_future is None:
            if not self.reset.service_is_ready():
                return "WAIT_RESET_SERVICE"
            self.reset_future = self.reset.call_async(Trigger.Request())
        if not self.reset_future.done():
            return "RESETTING"
        if self.reset_future.exception() is not None or not self.reset_future.result().success:
            self.node.get_logger().error("시뮬레이터 리셋에 실패해 정지합니다.")
            return "RESET_FAILED"
        if self.reset_time is None:
            self.reset_time = now
        if now - self.reset_time < SETTLE:
            return "SETTLING"
        if min(self.odom_time, self.imu_time) <= self.reset_time:
            return "SETTLING"
        if math.hypot(*self.odom_position) > RESET_ORIGIN_TOLERANCE:
            return "RESET_POSE_MISMATCH"
        self.start_time = now
        return "DRIVING"

    def status(self):
        return dict(state=self.state, progress_m=round(self.progress_m, 1), speed=round(self.speed, 2))
