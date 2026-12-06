import argparse
import csv
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDrive
from av_sim_bringup.scenario_score import kind_name, load_result
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from team_07.control import LATCHED, fault, target_speed
from team_07.driver import CAMERA_QOS, Driver, to_bgr
from team_07.route import SENSOR_TIMEOUT, CampusRoute, quaternion_yaw
from team_07.settings import RECORDER_NODE_NAME, configured_domain_id

DATA = Path(__file__).resolve().parent
ROOT = DATA.parents[1]
ROUTE = ROOT / "UnitySim/Build/Linux/AvSim_Data/StreamingAssets/scenario/route.json"
REFERENCE_COURSE = DATA / "reference_course.csv"
DEFAULT_RESULT = DATA / "plans/seed_1035142716.json"
APPROACH_M = (25.0, 12.0, 6.0)
WINDOW_M = 1.0


def read_reference_course():
    with REFERENCE_COURSE.open(encoding="utf-8", newline="") as stream:
        rows = [
            (row["kind"], (float(row["north_m"]), float(row["west_m"])))
            for row in csv.DictReader(stream)
        ]
    spawn = next(point for kind, point in rows if kind == "spawn")
    return spawn, [point for kind, point in rows if kind == "course"]


class RouteTracker:
    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        samples = np.r_[np.arange(0, along[-1], 0.5), along[-1]]
        self.points = np.column_stack([
            np.interp(samples, along, points[:, axis]) for axis in range(2)
        ])
        self.s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))]
        self.index = 0

    def update(self, position):
        lo, hi = max(0, self.index - 4), min(len(self.points), self.index + 60)
        index = lo + int(np.argmin(np.linalg.norm(self.points[lo:hi] - position, axis=1)))
        self.index = max(self.index, index)
        return float(np.linalg.norm(self.points[self.index] - position))

    def pursuit(self, position, yaw, speed):
        lookahead = float(np.clip(2.5 + abs(speed) * 0.35, 3.0, 4.5))
        target_index = min(len(self.points) - 1, np.searchsorted(self.s, self.s[self.index] + lookahead))
        rear_axle = position - 1.25 * np.array([math.cos(yaw), math.sin(yaw)])
        delta = self.points[target_index] - rear_axle
        lateral = -math.sin(yaw) * delta[0] + math.cos(yaw) * delta[1]
        curvature = 2 * lateral / max(float(np.dot(delta, delta)), 1.0)
        return math.atan(2.5 * curvature), curvature


class CaptureRoute(CampusRoute):
    def __init__(self, node):
        super().__init__(node)
        spawn, points = read_reference_course()
        self.spawn = np.array(spawn)
        self.tracker = RouteTracker(points)
        self.origin_yaw = None
        self.position = None
        self.lateral_error = 0.0

    def on_odom(self, msg, now=None):
        p = msg.pose.pose.position
        yaw = quaternion_yaw(msg.pose.pose.orientation)
        speed = msg.twist.twist.linear.x
        if yaw is None or not all(math.isfinite(v) for v in (p.x, p.y, speed)):
            return
        self.odom_position = p.x, p.y
        self.odom_yaw = yaw
        self.speed = speed
        self.odom_time = time.monotonic() if now is None else now

    def update(self, now=None):
        if self.state in ("COMPLETE",) + LATCHED:
            return self.state
        now = time.monotonic() if now is None else now
        state = super().update(now)
        if state != "DRIVING":
            return state
        if self.origin_yaw is None:
            self.origin_yaw = self.yaw - self.odom_yaw
        c, s = math.cos(self.origin_yaw), math.sin(self.origin_yaw)
        x, y = self.odom_position
        self.position = self.spawn + [c * x - s * y, s * x + c * y]
        self.lateral_error = self.tracker.update(self.position)
        self.progress_m = float(self.tracker.s[self.tracker.index])
        problem = fault(self.lateral_error, now - self.odom_time)
        if problem:
            self.node.get_logger().error(f"경로에서 {self.lateral_error:.1f} m 벗어나 촬영 주행을 정지합니다.")
            self.state = problem
        elif self.remaining_m < 1.0 and abs(self.speed) < 0.15:
            self.state = "COMPLETE"
        return self.state

    @property
    def remaining_m(self):
        return float(self.tracker.s[-1]) - self.progress_m

    def command(self, cruise):
        angle, curvature = self.tracker.pursuit(self.position, self.yaw, self.speed)
        return angle, target_speed(cruise, curvature, self.remaining_m)

    def status(self):
        status = super().status()
        status.update(total_m=round(float(self.tracker.s[-1]), 1), lateral_error_m=round(self.lateral_error, 3))
        return status


class CaptureDriver(Driver):
    def __init__(self):
        super().__init__(motion_type=CaptureRoute)

    def decide(self):
        if time.monotonic() - self.image_time > SENSOR_TIMEOUT:
            self.view = None
        steering, speed = self.route.command(self.cruise)
        if self.view is None:
            return 0.0, steering
        speed = self.school_zone.limit_speed(speed)
        speed = self.signal.limit_speed(speed, self.route.speed, self.route.progress_m)
        return speed, steering + self.view.correction


@dataclass(frozen=True)
class CapturePoint:
    view_s: float
    anchor_s: float
    targets: str


def capture_points(route, result):
    anchors = defaultdict(list)
    for order, light in enumerate(route["signals"], 1):
        anchors[light["stopS"]].append(f"signal_{order}_id_{light['id']}")
    for order, event in enumerate(result["plan"]["events"], 1):
        name = kind_name(event["kind"])
        label = f"event_{order}_{name}"
        if name == "SchoolZone":
            anchors[event["s"]].append(label + "_start")
            anchors[event["s"] + event["length"]].append(label + "_end")
        else:
            anchors[event["s"]].append(label)
    points = []
    for anchor, names in anchors.items():
        views = {max(0.0, anchor - offset) for offset in APPROACH_M}
        points.extend(CapturePoint(s, anchor, "+".join(names)) for s in views)
    return sorted(points, key=lambda p: (p.view_s, p.anchor_s))


def map_pose(samples, s):
    s = min(max(s, 0.0), len(samples) - 1)
    i = min(int(s), len(samples) - 2)
    a, b = samples[i:i + 2]
    de, dn = b["x"] - a["x"], b["y"] - a["y"]
    return a["x"] + (s - i) * de, a["y"] + (s - i) * dn, math.degrees(math.atan2(de, dn)) % 360.0


def write_plan(stream, points, samples):
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(("point", "targets", "anchor_s_m", "anchor_e_m", "anchor_n_m",
                  "view_s_m", "view_e_m", "view_n_m", "heading_deg_from_north"))
    for number, point in enumerate(points, 1):
        east, north, _ = map_pose(samples, point.anchor_s)
        view_east, view_north, heading = map_pose(samples, point.view_s)
        values = (point.anchor_s, east, north, point.view_s, view_east, view_north, heading)
        out.writerow((number, point.targets, *(f"{value:.2f}" for value in values)))


class TargetRecorder(Node):
    def __init__(self, points, folder):
        super().__init__(RECORDER_NODE_NAME)
        self.points = points
        self.folder = folder
        self.index = self.saved = 0
        self.state = ""
        self.progress = 0.0
        self.state_time = -math.inf
        self.camera_ready = False
        self.create_subscription(String, "/team/route_state", self.on_status, 1)
        self.create_subscription(Image, "/camera/image_raw", self.on_image, CAMERA_QOS)

    def on_status(self, msg):
        status = json.loads(msg.data)
        self.state = status["state"]
        self.progress = status["progress_m"]
        self.state_time = time.monotonic()

    def on_image(self, msg):
        self.camera_ready = True
        if self.state != "DRIVING" or time.monotonic() - self.state_time > SENSOR_TIMEOUT:
            return
        while self.index < len(self.points):
            point = self.points[self.index]
            if self.progress < point.view_s - WINDOW_M:
                return
            self.index += 1
            if self.progress > point.view_s + WINDOW_M:
                continue
            name = f"{self.index:03d}_{self.progress:06.1f}m.png"
            if not cv2.imwrite(str(self.folder / name), to_bgr(msg)):
                raise OSError(f"카메라 원본 저장 실패 {name}")
            self.saved += 1
            print(f"{name}  {point.targets}", flush=True)


def stop_simulator(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def collect(result, route, points):
    running = subprocess.run(["pgrep", "-x", "AvSim"], stdout=subprocess.DEVNULL)
    managed = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "avsim-erica.service"])
    if running.returncode == 0 or managed.returncode == 0:
        raise SystemExit("실행 중인 Unity가 있습니다. 수집하려는 시드로 새 판을 열 수 있도록 현재 판을 먼저 종료하세요.")
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    local_packages = ROOT / ".venv-yolo" / "lib" / version / "site-packages"
    if local_packages.is_dir():
        sys.path.append(str(local_packages))
    seed = result["seed"]
    folder = DATA / f"seed_{seed}" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    with (folder / "points.csv").open("w", newline="", encoding="utf-8") as stream:
        write_plan(stream, points, route["points"])
    print(f"시드 {seed}, 촬영 후보 {len(points)}곳. {folder}", flush=True)
    os.environ["ROS_DOMAIN_ID"] = str(configured_domain_id())
    rclpy.init()
    node = TargetRecorder(points, folder)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    sim = driver = None
    actual = folder / "scenario_result.json"
    start = time.monotonic()
    try:
        sim = subprocess.Popen([str(ROOT / "scripts/run-sim.sh"), "--seed", str(seed),
                                "--result", str(actual), "--headless"], cwd=ROOT,
                               stdin=subprocess.DEVNULL, start_new_session=True)
        while rclpy.ok() and node.index < len(points):
            executor.spin_once(timeout_sec=0.2)
            if sim.poll() is not None:
                raise RuntimeError("Unity가 종료됐습니다.")
            if node.camera_ready and driver is None:
                if node.count_publishers("/cmd_ackermann"):
                    raise RuntimeError("다른 차량 명령 발행 노드가 실행 중입니다.")
                driver = CaptureDriver()
                executor.add_node(driver)
            if node.state in ("OFF_ROUTE", "RESET_FAILED", "COMPLETE"):
                break
            if time.monotonic() - start > 1500:
                break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            executor.shutdown()
            if driver is not None and rclpy.ok():
                for _ in range(3):
                    driver.command.publish(AckermannDrive())
        finally:
            stop_simulator(sim)
        node.destroy_node()
        if driver is not None:
            driver.destroy_node()
            if driver.display:
                cv2.destroyAllWindows()
        rclpy.try_shutdown()
        print(f"{node.saved}/{len(points)}장. 최종 주행 상태 {node.state}, 추정 진행 거리 {node.progress:.1f} m", flush=True)
    if not actual.is_file() or load_result(actual)["plan"] != result["plan"]:
        raise SystemExit("촬영 판과 입력 미션 배치의 일치를 확인할 수 없습니다.")
    if node.saved < len(points):
        raise SystemExit("도달하지 못한 촬영 지점이 있습니다. 도달한 지점의 PNG는 보관했습니다.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", type=Path, nargs="?", default=DEFAULT_RESULT)
    parser.add_argument("--list", action="store_true", help="촬영 후보 좌표만 출력")
    args = parser.parse_args()
    route = json.loads(ROUTE.read_text(encoding="utf-8"))
    result = load_result(args.result)
    points = capture_points(route, result)
    if args.list:
        write_plan(sys.stdout, points, route["points"])
    else:
        collect(result, route, points)


if __name__ == "__main__":
    main()
