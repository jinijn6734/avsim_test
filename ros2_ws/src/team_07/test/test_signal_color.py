from pathlib import Path

import cv2
import numpy as np
import pytest

from team_07.signal_color import classify_signal_color
from team_07.signal_color_candidate import classify_signal_color as classify_candidate


GATE_FRAMES = Path(__file__).resolve().parents[4] / "datasets/sim_frames/20261125_140217_150689"
HORIZONTAL_BOX = (24, 14, 96, 38)
VERTICAL_BOX = (46, 8, 70, 80)


def signal_image(box, lights):
    rgb = np.full((96, 120, 3), 95, dtype=np.uint8)
    x1, y1, x2, y2 = box
    rgb[y1:y2, x1:x2] = 16
    for center, color in lights:
        cv2.circle(rgb, center, 7, color, -1)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


@pytest.mark.parametrize("box,position,rgb,expected", [
    (HORIZONTAL_BOX, (36, 26), (255, 0, 0), "red"),
    (HORIZONTAL_BOX, (84, 26), (255, 0, 42), "red"),
    (HORIZONTAL_BOX, (60, 26), (255, 154, 0), "yellow"),
    (HORIZONTAL_BOX, (36, 26), (0, 255, 42), "green"),
    (VERTICAL_BOX, (58, 20), (255, 0, 0), "red"),
    (VERTICAL_BOX, (58, 44), (255, 255, 0), "yellow"),
    (VERTICAL_BOX, (58, 68), (0, 255, 42), "green"),
])
def test_reads_illuminated_color_in_either_orientation(box, position, rgb, expected):
    assert classify_signal_color(signal_image(box, [(position, rgb)]), box) == expected


def test_nearby_color_outside_box_has_no_effect():
    image = signal_image(HORIZONTAL_BOX, [((103, 26), (255, 0, 0))])
    assert classify_signal_color(image, HORIZONTAL_BOX) == "unknown"
    cv2.circle(image, (36, 26), 7, (0, 255, 0), -1)
    assert classify_signal_color(image, HORIZONTAL_BOX) == "green"


def test_orange_core_and_red_rim_belong_to_one_lit_lamp():
    image = signal_image(HORIZONTAL_BOX, [((84, 26), (255, 25, 0))])
    cv2.circle(image, (84, 26), 5, (0, 128, 255), -1)
    assert classify_signal_color(image, HORIZONTAL_BOX) == "red"


@pytest.mark.parametrize("lights", [
    [],
    [((36, 26), (115, 0, 0))],
    [((60, 26), (255, 255, 230))],
    [((36, 26), (255, 0, 0)), ((84, 26), (0, 255, 0))],
])
@pytest.mark.parametrize("classifier", [classify_signal_color, classify_candidate])
def test_off_dim_glare_and_competing_lights_are_unknown(lights, classifier):
    assert classifier(signal_image(HORIZONTAL_BOX, lights), HORIZONTAL_BOX) == "unknown"


def test_candidate_reads_red_in_yellow_housing_and_green_in_adjacent_head():
    original = Path(__file__).resolve().parents[4] / "datasets/public/traffic_lights/coco_horizontal/images/000000489482.jpg"
    if not original.is_file():
        pytest.skip("COCO 가로 신호 원본이 필요합니다")
    image = cv2.imread(str(original))
    assert classify_candidate(image, (172, 125, 269, 151)) == "red"
    assert classify_candidate(image, (396, 157, 419, 224)) == "green"


@pytest.mark.parametrize("peak", [80, 175])
@pytest.mark.parametrize("horizontal", [True, False])
def test_candidate_requires_warm_light_inside_the_housing(peak, horizontal):
    image = np.full((9, 23, 3), 12, dtype=np.uint8)
    image[0:2, 10:13] = (8, peak, peak)
    if not horizontal:
        image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    height, width = image.shape[:2]
    assert classify_candidate(image, (0, 0, width, height)) == "unknown"


@pytest.mark.parametrize("peak", [80, 175])
def test_candidate_reads_a_centered_amber_lamp_at_both_exposures(peak):
    image = np.full((9, 23, 3), 12, dtype=np.uint8)
    cv2.circle(image, (11, 4), 2, (8, peak, peak), -1)
    assert classify_candidate(image, (0, 0, 23, 9)) == "yellow"


def test_candidate_withholds_yellow_for_a_pale_yellow_green_reflection():
    image = np.full((15, 7, 3), 35, dtype=np.uint8)
    cv2.circle(image, (3, 7), 2, (75, 153, 137), -1)
    assert classify_candidate(image, (0, 0, 7, 15)) == "unknown"


def test_smaller_opposing_lamp_in_same_horizontal_head_has_no_single_state():
    image = np.full((22, 68, 3), 20, dtype=np.uint8)
    cv2.circle(image, (11, 11), 8, (0, 0, 255), -1)
    cv2.circle(image, (53, 11), 3, (35, 150, 3), -1)
    assert classify_candidate(image, (0, 0, 68, 22)) == "unknown"


@pytest.mark.parametrize("timestamp,box", [
    ("11_16_30.747877086", (284, 280, 293, 286)),
    ("11_27_06.031047584", (328, 289, 334, 295)),
])
def test_small_head_with_a_red_lamp_and_cyan_background_is_withheld(timestamp, box):
    path = Path(__file__).resolve().parents[4] / "datasets/preprocessed/event_detection_signal_color_80_5_15/images/test"
    frame = path / f"s2tld_1080_2020-04-04__2020-04-04 {timestamp}.png"
    if not frame.is_file():
        pytest.skip("S²TLD 전처리 영상이 필요합니다")
    image = cv2.imread(str(frame))
    assert classify_candidate(image, box) == "unknown"


def test_small_upright_red_lamp_is_read_against_the_other_two_chambers():
    path = Path(__file__).resolve().parents[4] / "datasets/preprocessed/event_detection_signal_color_80_5_15/images/test"
    frame = path / "bosch__official-test-drive__25508.png"
    if not frame.is_file():
        pytest.skip("Bosch 전처리 영상이 필요합니다")
    assert classify_candidate(cv2.imread(str(frame)), (440, 286, 445, 297)) == "red"


@pytest.mark.parametrize("green,expected", [(120, "unknown"), (220, "green")])
def test_green_dominance_requires_light_when_the_blue_channel_is_clipped(green, expected):
    image = np.full((20, 9, 3), 90, dtype=np.uint8)
    image[:10] = 25
    image[13:15, 4:6] = (0, green, 35)
    assert classify_candidate(image, (0, 0, 9, 20)) == expected


@pytest.mark.parametrize("bgr_rise,expected", [
    ((0, 8, 88), "red"),
    ((0, 49, 90), "yellow"),
    ((65, 94, 0), "green"),
])
def test_local_brightness_in_a_gradually_fading_dim_lamp(bgr_rise, expected):
    yy, xx = np.ogrid[:48, :30]
    light = np.exp(-((xx - 14) ** 2 + (yy - 22) ** 2) / (2 * 2.5 ** 2))
    crop = np.round(18 + light[:, :, None] * bgr_rise).astype(np.uint8)
    assert classify_candidate(crop, (0, 0, 30, 48)) == expected


def test_red_rim_around_an_overexposed_lamp():
    root = Path(__file__).resolve().parents[4] / "datasets/public/traffic_lights/s2tld/1080x1920"
    frame = root / "S2TLD（1080x1920）/JPEGImages/2020-04-04 11_09_12.591295365.jpg"
    if not frame.is_file():
        pytest.skip("S²TLD 원본 영상이 필요합니다")
    assert classify_candidate(cv2.imread(str(frame)), (1299, 25, 1368, 64)) == "red"


@pytest.mark.parametrize("bgr,color", [((50, 55, 255), "red"), ((85, 255, 255), "yellow"), ((125, 255, 30), "green")])
def test_visible_lamp_arc_at_the_camera_top(bgr, color):
    image = np.full((60, 100, 3), 115, np.uint8)
    box = (20, 0, 80, 12)
    image[:12, 20:80] = 12
    cv2.circle(image, (50, -6), 8, bgr, -1)
    assert classify_candidate(image, box) == color


@pytest.mark.parametrize("box", [(-12, 14, -1, 38), (32, 26, 32, 30), (36, 26, 39, 29)])
def test_empty_and_unresolved_boxes_are_unknown(box):
    image = signal_image(HORIZONTAL_BOX, [((36, 26), (255, 0, 0))])
    assert classify_signal_color(image, box) == "unknown"


@pytest.mark.parametrize("frame,box,expected", [
    (1, (290, 82, 346, 108), "green"),
    (21, (291, 78, 345, 103), "yellow"),
    (31, (287, 77, 345, 103), "red"),
])
def test_saved_avsim_gate_light(frame, box, expected):
    if not GATE_FRAMES.is_dir():
        pytest.skip("정문 신호 촬영 영상이 필요합니다")
    image = cv2.imread(str(GATE_FRAMES / f"{frame:06}.png"))
    assert image is not None
    assert classify_signal_color(image, box) == expected
