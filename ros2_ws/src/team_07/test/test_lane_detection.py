from pathlib import Path

import cv2
import numpy as np
import pytest

from team_07.road_vision import inspect_road


PROJECT = Path(__file__).resolve().parents[4]
NO_SCENARIO_RUN = PROJECT / "datasets/sim_frames/20261125_114035_172492"


def assert_no_lane(frame, view):
    assert not view.lane_points
    assert view.correction == 0.0
    assert view.lane_mask.shape == view.caution_mask.shape == frame.shape[:2]
    assert not view.lane_mask.any()
    assert not view.caution_mask.any()


def test_crosswalk_bars_do_not_complete_a_single_visible_lane_edge():
    frame = np.full((480, 640, 3), 76, np.uint8)
    white = (245, 245, 245)
    cv2.line(frame, (326, 218), (520, 465), white, 5)
    for far_left, far_right, near_left, near_right in (
        (144, 163, -12, 25),
        (190, 208, 72, 111),
        (234, 256, 156, 199),
        (279, 300, 243, 284),
        (324, 346, 328, 368),
    ):
        bar = np.array([(far_left, 287), (far_right, 287), (near_right, 352), (near_left, 352)], np.int32)
        cv2.fillConvexPoly(frame, bar, white)
    assert_no_lane(frame, inspect_road(frame))


def test_both_lane_regions_follow_a_gentle_curve():
    frame = np.full((480, 640, 3), 125, np.uint8)
    rows = [247, 280, 315, 360, 400]
    left_edge = [294, 232, 162, 81, 17]
    right_edge = [403, 444, 482, 543, 604]
    cv2.polylines(frame, [np.column_stack((left_edge, rows)).astype(np.int32)], False, (5, 230, 240), 5)
    cv2.polylines(frame, [np.column_stack((right_edge, rows)).astype(np.int32)], False, (245, 245, 245), 5)
    view = inspect_road(frame)
    assert len(view.lane_points) >= 3
    assert view.lane_points[-1][1] - view.lane_points[0][1] >= 75
    assert view.lane_mask.shape == view.caution_mask.shape == frame.shape[:2]
    assert view.lane_mask.dtype == view.caution_mask.dtype == np.uint8
    for left, row, right in view.lane_points:
        assert left == pytest.approx(np.interp(row, rows, left_edge), abs=8)
        assert right == pytest.approx(np.interp(row, rows, right_edge), abs=8)
        assert view.lane_mask[row, (left + right) // 2]
    left, row, right = view.lane_points[len(view.lane_points) // 2]
    assert view.caution_mask[row, :left].any()
    assert view.caution_mask[row, right + 1:].any()
    assert not np.logical_and(view.lane_mask, view.caution_mask).any()


@pytest.mark.parametrize("left,right", [
    pytest.param(None, ((315, 218), (644, 465)), id="one-edge"),
    pytest.param(((104, 242), (-31, 425)), ((135, 242), (273, 425)), id="road-to-left"),
])
def test_missing_ego_boundaries_leave_regions_empty(left, right):
    frame = np.full((480, 640, 3), 76, np.uint8)
    if left:
        cv2.line(frame, *left, (5, 230, 240), 5)
    cv2.line(frame, *right, (245, 245, 245), 5)
    assert_no_lane(frame, inspect_road(frame))


def test_outer_white_edges_do_not_form_one_lane_across_yellow_divider():
    frame = np.full((480, 640, 3), 76, np.uint8)
    for slope, paint in ((-1.4, (240, 240, 240)), (0.4, (5, 230, 240)), (2, (240, 240, 240))):
        cv2.line(frame, (320, 212), (round(320 + 243 * slope), 455), paint, 5)
    assert_no_lane(frame, inspect_road(frame))


def test_blank_frame_drops_previous_lane_regions():
    approach = np.full((480, 640, 3), 125, np.uint8)
    cv2.line(approach, (320, 212), (0, 430), (5, 230, 240), 5)
    cv2.line(approach, (320, 212), (639, 430), (245, 245, 245), 5)
    previous = inspect_road(approach, stamp_ns=1_000_000_000)
    assert previous.lane_points
    assert previous.lane_mask.any()
    frame = np.zeros_like(approach)
    view = inspect_road(frame, stamp_ns=1_050_000_000, previous=previous)
    assert view.stamp_ns == 1_050_000_000
    assert_no_lane(frame, view)


def test_recent_discontinuous_lane_is_rejected_but_old_frame_expires():
    images = []
    for center in (275, 365):
        frame = np.full((480, 640, 3), 100, np.uint8)
        cv2.line(frame, (center, 212), (center - 236, 448), (5, 230, 240), 4)
        cv2.line(frame, (center, 212), (center + 236, 448), (240, 240, 240), 4)
        images.append(frame)
    previous = inspect_road(images[0], stamp_ns=1_000_000_000)
    assert previous.lane_valid
    assert_no_lane(images[1], inspect_road(images[1], previous=previous, stamp_ns=1_050_000_000))
    assert inspect_road(images[1], previous=previous, stamp_ns=1_400_000_000).lane_valid


def saved_frame(path):
    if not path.is_file():
        pytest.skip(f"Saved Unity frame unavailable: {path.name}")
    frame = cv2.imread(str(path))
    assert frame is not None
    return frame


def test_no_scenario_gate_regions_follow_visible_boundaries_above_crosswalk():
    view = inspect_road(saved_frame(NO_SCENARIO_RUN / "000001.png"))
    assert view.lane_points
    left, rows, right = np.asarray(view.lane_points).T
    assert rows.min() <= 245 <= rows.max() < 287
    assert np.interp(245, rows, left) == pytest.approx(291, abs=4)
    assert np.interp(245, rows, right) == pytest.approx(344, abs=4)
    assert not view.lane_mask[287:].any()
    assert not view.caution_mask[287:].any()


@pytest.mark.parametrize("frame_name,marks", [
    ("000023.png", [(290, 257, 395), (320, 232, 424), (380, 181, 480)]),
    ("000043.png", [(317, 306, 481), (350, 318, 549), (365, 321, 580), (386, 306, 623)]),
    ("000047.png", [(290, 230, 364), (320, 210, 394), (380, 171, 453)]),
])
def test_no_scenario_lane_edges_on_straight_and_median_bend(frame_name, marks):
    view = inspect_road(saved_frame(NO_SCENARIO_RUN / frame_name))
    assert view.lane_valid
    left, rows, right = np.asarray(view.lane_points).T
    for row, expected_left, expected_right in marks:
        assert rows[0] <= row <= rows[-1]
        assert np.interp(row, rows, left) == pytest.approx(expected_left, abs=5)
        assert np.interp(row, rows, right) == pytest.approx(expected_right, abs=5)


def test_no_scenario_junction_and_raised_median():
    for frame_name in ("000035.png", "000037.png"):
        junction = saved_frame(NO_SCENARIO_RUN / frame_name)
        assert_no_lane(junction, inspect_road(junction))
    for frame_name, row, island_x in (("000040.png", 250, 319), ("000041.png", 270, 300),
                                      ("000042.png", 285, 250)):
        view = inspect_road(saved_frame(NO_SCENARIO_RUN / frame_name))
        assert not view.lane_mask[row, island_x]


def test_no_scenario_keyboard_departure_drops_both_regions():
    drive = PROJECT / "datasets/sim_frames/20261125_140359_805613"
    before = inspect_road(saved_frame(drive / "000023.png"))
    assert before.lane_valid
    roadside = saved_frame(drive / "000034.png")
    assert_no_lane(roadside, inspect_road(roadside, previous=before))
