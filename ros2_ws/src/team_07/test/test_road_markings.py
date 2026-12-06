from pathlib import Path

import cv2
import numpy as np
import pytest

from team_07.road_vision import inspect_road


SIM_FRAMES = Path(__file__).resolve().parents[4] / "datasets/sim_frames"


def approach():
    image = np.full((480, 640, 3), 125, np.uint8)
    cv2.line(image, (320, 212), (60, 470), (5, 230, 240), 5)
    cv2.line(image, (320, 212), (580, 470), (245, 245, 245), 5)
    return image


def fill_marking(image, left, right, color):
    polygon = np.array([
        (round(320 + (2 * fraction - 1) * (row - 212) * 260 / 258), row)
        for row, fraction in ((267, left), (267, right), (334, right), (334, left))
    ], dtype=np.int32)
    cv2.fillConvexPoly(image, polygon, color)


@pytest.mark.parametrize("left,right,expected", [(0.08, 0.92, True), (-0.9, -0.08, False)])
def test_red_pavement_requires_coverage_inside_ego_lane(left, right, expected):
    image = approach()
    fill_marking(image, left, right, (38, 42, 115))
    cv2.circle(image, (320, 88), 20, (0, 0, 255), -1)
    view = inspect_road(image)
    assert view.red_pavement is expected
    assert view.crosswalk is False


@pytest.mark.parametrize("starts,expected", [
    ((0.15, 0.50), True),
    ((-0.29, 0.08), True),
    ((-0.44, -0.18), False),
])
def test_crosswalk_stripes_need_to_reach_ego_lane(starts, expected):
    image = approach()
    for start in starts:
        fill_marking(image, start, start + 0.16, (245, 245, 245))
    assert inspect_road(image).crosswalk is expected


def test_single_stop_line_is_separate_from_crosswalk():
    image = approach()
    cv2.line(image, (247, 295), (393, 295), (245, 245, 245), 4)
    view = inspect_road(image)
    assert view.line_row == pytest.approx(297, abs=2)
    assert view.crosswalk is False


def test_missing_lane_leaves_markings_unknown():
    image = np.full((480, 640, 3), (38, 42, 115), np.uint8)
    view = inspect_road(image)
    assert view.red_pavement is None
    assert view.crosswalk is None


def test_no_scenario_gate_detects_crosswalk_beyond_observed_lane_rows():
    path = SIM_FRAMES / "20261125_114035_172492/000001.png"
    if not path.is_file():
        pytest.skip("Needs the saved no-scenario gate frame")
    view = inspect_road(cv2.imread(str(path)))
    assert not view.lane_mask[287:].any()
    assert view.crosswalk is True
    assert view.red_pavement is False
    assert view.line_row == pytest.approx(445, abs=2)
