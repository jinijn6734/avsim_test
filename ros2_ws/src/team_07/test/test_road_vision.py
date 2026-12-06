import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from team_07.control import SignalApproach
from team_07.road_vision import inspect_road, processing_view
from team_07.signal_state import SignalStateDetector, forward_signal


EVENTS = Path(__file__).resolve().parents[4] / "docs/assignment/events"
MODELS = Path(__file__).resolve().parents[1] / "models"
SIM_FRAMES = Path(__file__).resolve().parents[4] / "datasets/sim_frames"


@pytest.fixture(scope="module")
def signal_detector():
    return SignalStateDetector(MODELS / "yolo26s.pt")


def approach_image(color, shift=0, line_y=295):
    image = np.full((480, 640, 3), 125, np.uint8)
    cv2.line(image, (320 + shift, 212), (shift - 70, 465), (5, 230, 240), 5)
    cv2.line(image, (320 + shift, 212), (710 + shift, 465), (245, 245, 245), 5)
    if line_y:
        cv2.line(image, (245 + shift, line_y), (395 + shift, line_y), (245, 245, 245), 4)
    cv2.rectangle(image, (278, 63), (356, 89), (12, 12, 12), -1)
    if color:
        x, bgr = {"red": (292, (0, 0, 255)), "yellow": (317, (0, 255, 255)),
                  "green": (342, (0, 255, 0))}[color]
        cv2.circle(image, (x, 76), 9, bgr, -1)
    return image


@pytest.mark.parametrize("name,color", [("late-crosser", "red"), ("crosswalk-waiter", "green")])
def test_forward_lamp_and_no_ego_stop_line_in_assignment_photos(name, color, signal_detector):
    frame = cv2.imread(str(EVENTS / f"{name}.jpg"))
    view = inspect_road(frame, detection=signal_detector.predict(frame))
    assert view.signal == color
    assert 280 < view.lamp[4] < 360
    assert view.bumper_distance is None


def test_bbox_and_cv_on_recorded_gate_and_unsignalized_crossing(signal_detector):
    for idx, color in ((1, "green"), (21, "yellow"), (31, "red")):
        frame = cv2.imread(str(SIM_FRAMES / "20261125_140217_150689" / f"{idx:06d}.png"))
        state, lamp = signal_detector.predict(frame)
        assert state == color and lamp is not None
        assert 285 < lamp[4] < 350
    crossing = cv2.imread(str(EVENTS / "unsignalized-crossing.jpg"))
    assert signal_detector.predict(crossing) == ("unknown", None)


def test_stop_line_tracks_ego_lane_paint_before_two_crosswalks():
    def observe(frame, run="20261125_114959_206682"):
        if not (SIM_FRAMES / run).is_dir():
            pytest.skip("미션 없는 주행의 저장 영상이 필요합니다")
        image = cv2.imread(str(SIM_FRAMES / run / f"{frame:06d}.png"))
        assert image is not None
        return inspect_road(image)

    assert observe(1).line_row == pytest.approx(445, abs=2)
    assert observe(12).line_row == pytest.approx(451, abs=2)
    distances = []
    for frame, row in ((29, 242), (31, 257), (33, 292), (34, 341), (35, 464)):
        view = observe(frame)
        assert view.line_row == pytest.approx(row, abs=2)
        distances.append(view.bumper_distance)
    assert all(far > near >= 0 for far, near in zip(distances, distances[1:]))
    for frame in (16, 36, 44):
        view = observe(frame)
        assert view.line_row is None
        assert view.bumper_distance is None
    assert observe(34, "20261125_114035_172492").line_row == pytest.approx(407, abs=2)
    assert observe(39, "20261125_114035_172492").line_row is None


@pytest.mark.parametrize("shift,sign", [(-24, 1), (24, -1)])
def test_lane_steering_sign_and_processing_display(shift, sign):
    frame = approach_image("yellow", shift, line_y=0)
    view = inspect_road(frame)
    assert view.correction * sign > 0
    assert view.signal == "unknown"
    assert processing_view(frame, view, 2.5, view.correction, False).shape == (480, 1280, 3)


def test_generic_box_limits_color_reading_to_the_selected_head():
    frame = approach_image("green")
    main = [278, 63, 357, 90, 0.92, 3]
    cv2.circle(frame, (245, 75), 15, (0, 0, 255), -1)
    pedestrian = [223, 53, 266, 98, 0.99, 0]
    assert forward_signal(frame, [pedestrian], [3], 320) == ("unknown", None)
    assert forward_signal(frame, [pedestrian, main], [3], 320)[0] == "green"
    dark = approach_image(None)
    assert forward_signal(dark, [main], [3], 320) == ("unknown", (278, 63, 79, 27, 317.5))
    left = [236, 63, 310, 90, 0.92, 3]
    right = [330, 63, 404, 90, 0.92, 3]
    assert forward_signal(frame, [left, right], [3], 320) == ("unknown", None)


def test_forward_signal_uses_calibrated_color_inside_the_rounded_box():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:48, :30]
    light = np.exp(-((xx - 14) ** 2 + (yy - 22) ** 2) / (2 * 2.5 ** 2))
    frame[8:56, 65:95] = np.round(18 + light[:, :, None] * (0, 49, 90)).astype(np.uint8)
    selected = forward_signal(frame, [(65.3, 8.7, 94.5, 55.6, 0.9, 3)], [3], 80)
    assert selected == ("yellow", (65, 8, 30, 48, 80.0))


@pytest.mark.parametrize("scale", [1, 2])
def test_signal_roi_checks_position_and_resolution_scaled_size_before_reading(monkeypatch, scale):
    frame = np.zeros((480 * scale, 640 * scale, 3), np.uint8)
    calls = []

    def read(image, box):
        calls.append(box)
        return "green"

    monkeypatch.setattr("team_07.signal_state.classify_signal_color", read)

    def box(x, y, w, h, conf=0.99):
        return [scale * v for v in (x, y, x + w, y + h)] + [conf, 3]

    rejected = [box(312, 100, 16, 7), box(313, 100, 15, 8),
                box(30, 100, 70, 20), box(300, 220, 45, 16)]
    assert forward_signal(frame, rejected, [3], 320 * scale) == ("unknown", None)
    assert not calls
    accepted = box(312, 100, 16, 8, 0.80)
    assert forward_signal(frame, [*rejected, accepted], [3], 320 * scale)[0] == "green"
    assert calls == [tuple(accepted[:4])]


@pytest.mark.parametrize("names,sign_ids", [
    ({3: "traffic_light", 4: "school_zone_sign"}, [4]),
    ({3: "traffic_light", 4: "crosswalk", 5: "school_zone_start", 6: "school_zone_end"}, [5, 6]),
    ({3: "traffic light", 4: "stop sign"}, []),
])
def test_single_detector_pass_requests_the_signal_and_supported_school_signs(tmp_path, monkeypatch, names, sign_ids):
    requests = []

    def detections(image, **kwargs):
        assert image.shape == (640, 640, 3)
        assert np.array_equal(image[80:560], approach_image("green"))
        assert np.all(image[:80] == 114) and np.all(image[560:] == 114)
        requests.append(kwargs["classes"])
        sign_class = sign_ids[-1] if sign_ids else 4
        rows = np.array([[278, 143, 357, 170, 0.92, 3], [400, 225, 450, 286, 0.8, sign_class],
                         [300, 12, 345, 38, 0.99, 3]])
        return [SimpleNamespace(boxes=SimpleNamespace(data=SimpleNamespace(cpu=lambda: rows)))]

    model = SimpleNamespace(names=names, predict=detections)
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False), set_num_threads=lambda _: None,
                            get_num_threads=lambda: 1)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda *args, **kwargs: model))
    weights = tmp_path / "model.pt"
    weights.touch()
    detector = SignalStateDetector(weights)
    signal, sign_seen = detector.predict_scene(approach_image("green"))
    assert requests == [[3, *sign_ids]]
    assert signal == ("green", (278, 63, 79, 27, 317.5)) and sign_seen == bool(sign_ids)


def test_approach_holds_red_or_yellow_until_two_matching_green_frames():
    light = SignalApproach()
    box = (278, 63, 79, 27, 317.5)
    red = inspect_road(approach_image("red"), detection=("red", box))
    yellow = inspect_road(approach_image("yellow"), detection=("yellow", box))
    green = inspect_road(approach_image("green"), detection=("green", box))
    unknown = inspect_road(approach_image(None, line_y=0))
    assert 3 < red.bumper_distance < 5
    light.observe(red, 0)
    assert light.limit_speed(5, 0, 0) == 0
    light.observe(green, 0)
    light.observe(unknown, 0)
    light.observe(green, 0)
    assert light.limit_speed(5, 0, 0) == 0
    light.observe(green, 0)
    assert light.limit_speed(5, 0, 0) == 5
    light.observe(unknown, 15)
    light.observe(yellow, 20)
    assert 0 < light.limit_speed(5, 2, 20) < 5
    light.observe(unknown, 22)
    assert light.limit_speed(5, 4, 22) == 0
    assert light.limit_speed(5, 0, 22) == 0
    distant_green = inspect_road(cv2.resize(approach_image("green"), (320, 240)),
                                 detection=("green", (139, 31, 39, 13, 159)))
    light.observe(distant_green, 22)
    light.observe(distant_green, 22)
    assert light.limit_speed(5, 0, 22) == 0
    light.observe(green, 22)
    light.observe(green, 22, fresh_sequence=False)
    assert light.limit_speed(5, 0, 22) == 0
    light.observe(green, 22)
    assert light.limit_speed(5, 0, 22) == 5
    light.observe(unknown, 30)
    light.observe(inspect_road(approach_image("red", line_y=0), detection=("red", box)), 30)
    assert light.limit_speed(5, 3, 30) == 5
