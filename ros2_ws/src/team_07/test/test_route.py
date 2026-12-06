import math
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from team_07.route import CampusRoute


class FakeClient:
    def __init__(self, success=True):
        self.calls = 0
        self.success = success

    def service_is_ready(self):
        return True

    def call_async(self, request):
        self.calls += 1
        return SimpleNamespace(done=lambda: True, exception=lambda: None,
                               result=lambda: SimpleNamespace(success=self.success))


class FakeNode:
    def __init__(self, success=True):
        self.client = FakeClient(success)

    def create_client(self, kind, name):
        assert name == "/reset_simulation"
        return self.client

    def get_logger(self):
        return SimpleNamespace(info=lambda message: None, error=lambda message: None)


def quaternion(yaw):
    return SimpleNamespace(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


def odom(x=0.0, y=0.0, yaw=0.0, speed=0.0):
    return SimpleNamespace(
        pose=SimpleNamespace(pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y), orientation=quaternion(yaw))),
        twist=SimpleNamespace(twist=SimpleNamespace(linear=SimpleNamespace(x=speed))))


def imu(yaw=0.7):
    return SimpleNamespace(orientation=quaternion(yaw), orientation_covariance=[0.0] * 9)


def start(route):
    route.on_odom(odom(), now=0.0)
    route.on_imu(imu(), now=0.0)
    assert route.update(0.0) == "SETTLING"
    route.on_odom(odom(), now=2.1)
    route.on_imu(imu(), now=2.1)
    assert route.update(2.1) == "DRIVING"


def test_historical_course_is_outside_the_driving_package():
    assert find_spec("team_07.course") is None


def test_start_waits_for_both_sensors_and_resets_once():
    route = CampusRoute(FakeNode())
    assert route.update(0.0) == "WAIT_ODOM"
    route.on_odom(odom(), now=0.0)
    assert route.update(0.0) == "WAIT_IMU"
    start(route)
    assert route.node.client.calls == 1
    assert route.progress_m == 0.0


def test_progress_uses_forward_odom_displacement_and_heading_uses_imu():
    route = CampusRoute(FakeNode())
    start(route)
    route.on_imu(imu(-2.7), now=2.2)
    route.on_odom(odom(0.4, 0.1, speed=4.0), now=2.2)
    assert route.update(2.2) == "DRIVING"
    assert route.progress_m == pytest.approx(0.4)
    assert route.yaw == pytest.approx(-2.7)
    assert route.speed == 4.0

    route.on_odom(odom(0.4, 0.2), now=2.3)
    route.on_odom(odom(0.3, 0.2, speed=-1.0), now=2.4)
    assert route.update(2.4) == "DRIVING"
    assert route.progress_m == pytest.approx(0.4)


def test_reset_failure_does_not_enter_driving():
    route = CampusRoute(FakeNode(success=False))
    route.on_odom(odom(), now=0.0)
    route.on_imu(imu(), now=0.0)
    assert route.update(0.0) == "RESET_FAILED"
    assert route.update(3.0) == "RESET_FAILED"
    assert route.start_time is None


def test_start_checks_local_reset_origin():
    route = CampusRoute(FakeNode())
    route.on_odom(odom(), now=0.0)
    route.on_imu(imu(), now=0.0)
    route.update(0.0)
    route.on_odom(odom(10.0), now=2.1)
    route.on_imu(imu(), now=2.1)
    assert route.update(2.1) == "RESET_POSE_MISMATCH"


def test_stale_sensors_stop_temporarily_and_recover():
    route = CampusRoute(FakeNode())
    start(route)
    route.on_imu(imu(), now=2.6)
    assert route.update(2.6) == "STALE_ODOM"
    route.on_odom(odom(), now=2.6)
    assert route.update(2.6) == "DRIVING"
    route.on_odom(odom(), now=3.1)
    assert route.update(3.1) == "STALE_IMU"
    route.on_imu(imu(), now=3.1)
    assert route.update(3.1) == "DRIVING"


def test_invalid_orientation_does_not_refresh_sensor_time():
    route = CampusRoute(FakeNode())
    start(route)
    bad = odom()
    bad.pose.pose.orientation.x = math.nan
    route.on_odom(bad, now=3.0)
    assert route.odom_time == 2.1
    bad_imu = imu()
    bad_imu.orientation.w = bad_imu.orientation.z = 0.0
    route.on_imu(bad_imu, now=3.0)
    assert route.imu_time == 2.1
