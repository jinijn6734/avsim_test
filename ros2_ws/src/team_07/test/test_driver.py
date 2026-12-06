from pathlib import Path
from types import MethodType, SimpleNamespace

import cv2
import numpy as np
import pytest

from team_07 import driver as driver_module
from team_07.control import SCHOOL_ZONE_SPEED, SchoolZone, SignalApproach
from team_07.driver import Driver, to_bgr
from team_07.yolo_scene import CLASS_NAMES, YoloFrames


def camera_message(frame, stamp_ns=1_000_000_000):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    stamp = SimpleNamespace(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
    return SimpleNamespace(
        height=rgb.shape[0], width=rgb.shape[1], step=rgb.strides[0],
        data=rgb.tobytes(), header=SimpleNamespace(stamp=stamp, frame_id="camera_link"),
    )


def driver_for():
    signal = SignalApproach()
    signal.start_gate = signal.waiting = False
    driver = SimpleNamespace(
        view=None, image_time=-1.0, camera_k=None, display=False,
        route=SimpleNamespace(state="DRIVING", progress_m=0.0, speed=3.0),
        yolo_frames=YoloFrames(),
        school_zone=SchoolZone(), signal=signal, cruise=5.0,
    )
    driver._observe_detection = MethodType(Driver._observe_detection, driver)
    driver._reset_observations = MethodType(Driver._reset_observations, driver)
    return driver


def detection_message(header, class_ids):
    box = SimpleNamespace(
        center=SimpleNamespace(position=SimpleNamespace(x=320.0, y=62.0)),
        size=SimpleNamespace(x=72.0, y=24.0),
    )
    return SimpleNamespace(header=header, detections=[
        SimpleNamespace(class_id=index, class_name=CLASS_NAMES[index], score=0.8, bbox=box)
        for index in class_ids
    ])


def observe_frame(driver, frame, stamp_ns=1_000_000_000, class_ids=()):
    msg = camera_message(frame, stamp_ns)
    Driver.on_image(driver, msg)
    Driver.on_detections(driver, detection_message(msg.header, class_ids))


def test_to_bgr_swaps_channels_and_drops_row_padding():
    rgb = np.zeros((2, 3, 3), np.uint8)
    rgb[0, 0] = (255, 0, 0)
    padded = np.zeros((2, 3 * 3 + 7), np.uint8)
    padded[:, :9] = rgb.reshape(2, 9)
    msg = SimpleNamespace(height=2, width=3, step=16, data=padded.tobytes())
    bgr = to_bgr(msg)
    assert bgr.shape == (2, 3, 3)
    assert tuple(bgr[0, 0]) == (0, 0, 255)


@pytest.mark.parametrize("shift,direction", [(-24, 1), (24, -1)])
def test_driver_steers_from_live_lane_and_stops_when_lane_or_camera_is_missing(monkeypatch, shift, direction):
    now = 1.0
    monkeypatch.setattr(driver_module, "time", SimpleNamespace(monotonic=lambda: now))
    driver = driver_for()
    road = np.full((480, 640, 3), 125, np.uint8)
    cv2.line(road, (320 + shift, 212), (shift - 70, 465), (5, 230, 240), 5)
    cv2.line(road, (320 + shift, 212), (710 + shift, 465), (245, 245, 245), 5)

    observe_frame(driver, road)
    assert driver.view.lane_valid
    speed, steering = Driver.decide(driver)
    assert speed > 0.0
    assert 0.0 < direction * steering <= 0.6

    now += 0.05
    observe_frame(driver, np.zeros_like(road), 1_050_000_000)
    assert not driver.view.lane_valid
    assert Driver.decide(driver) == (0.0, 0.0)

    now += 0.05
    observe_frame(driver, road, 1_100_000_000)
    assert Driver.decide(driver) == pytest.approx((speed, steering))
    now += 0.5
    assert Driver.decide(driver) == (0.0, 0.0)


def test_driver_caps_speed_only_after_school_sign_and_red_lane_are_observed(monkeypatch):
    path = Path(__file__).resolve().parents[4] / "docs/assignment/events/school-zone.jpg"
    if not path.is_file():
        pytest.skip("과제 보호구역 원본이 필요합니다")
    image = cv2.imread(str(path))
    now = 1.0
    driver = driver_for()
    monkeypatch.setattr(driver_module, "time", SimpleNamespace(monotonic=lambda: now))
    observe_frame(driver, image)
    assert driver.view.red_pavement is True and Driver.decide(driver)[0] > SCHOOL_ZONE_SPEED
    now += 0.05
    observe_frame(driver, image, 1_050_000_000, [4])
    assert driver.school_zone.active and Driver.decide(driver)[0] == SCHOOL_ZONE_SPEED


def road_with_lamp(color):
    image = np.full((480, 640, 3), 125, np.uint8)
    cv2.line(image, (320, 212), (-70, 465), (5, 230, 240), 5)
    cv2.line(image, (320, 212), (710, 465), (245, 245, 245), 5)
    image[50:74, 284:356] = 16
    cv2.circle(image, (296, 62), 7, color, -1)
    return image


def test_yolo_result_reads_its_own_pixels_and_expiry_stops_commands_with_a_live_lane(monkeypatch):
    now = 1.0
    monkeypatch.setattr(driver_module, "time", SimpleNamespace(monotonic=lambda: now))
    driver = driver_for()
    red = camera_message(road_with_lamp((0, 0, 255)))
    green = camera_message(road_with_lamp((42, 255, 0)), 1_050_000_000)
    Driver.on_image(driver, red)
    now = 1.05
    Driver.on_image(driver, green)

    wrong_camera = SimpleNamespace(stamp=red.header.stamp, frame_id="other_camera")
    Driver.on_detections(driver, detection_message(wrong_camera, [3]))
    assert driver.yolo_frames.current(now) is None

    Driver.on_detections(driver, detection_message(red.header, range(5)))
    scene = driver.yolo_frames.current(now)
    assert scene.view.signal == "red"
    assert scene.view.lamp == (284, 50, 72, 24, 320)
    assert [obj.class_name for obj in scene.objects] == list(CLASS_NAMES)
    assert scene.school_sign
    assert driver.view.stamp_ns == 1_050_000_000
    assert Driver.decide(driver)[0] > 0

    now = 1.46
    Driver.on_image(driver, camera_message(road_with_lamp((42, 255, 0)), 1_460_000_000))
    Driver.on_detections(driver, detection_message(green.header, [3]))
    assert driver.yolo_frames.current(now) is None
    assert driver.view.lane_valid
    assert Driver.decide(driver) == (0.0, 0.0)


def test_yolo_green_confirmation_uses_unique_matched_frames_and_empty_results(monkeypatch):
    now = 1.0
    monkeypatch.setattr(driver_module, "time", SimpleNamespace(monotonic=lambda: now))
    driver = driver_for()
    driver.signal = SignalApproach()
    image = road_with_lamp((42, 255, 0))

    for index, class_ids in enumerate(([3], [], [3], [3])):
        now = 1.0 + index * 0.05
        msg = camera_message(image, 1_000_000_000 + index * 50_000_000)
        detections = detection_message(msg.header, class_ids)
        Driver.on_detections(driver, detections)
        Driver.on_image(driver, msg)
        Driver.on_detections(driver, detections)
        scene = driver.yolo_frames.current(now)
        assert scene.view.signal == ("green" if class_ids else "unknown")
        assert driver.signal.waiting == (index < 3)

    driver.school_zone.active = True
    now += 0.05
    reset_image = camera_message(image, 50_000_000)
    Driver.on_image(driver, reset_image)
    assert driver.yolo_frames.current(now) is None
    assert driver.signal.start_gate and driver.signal.waiting
    assert not driver.school_zone.active
    Driver.on_detections(driver, detections)
    assert driver.yolo_frames.current(now) is None
