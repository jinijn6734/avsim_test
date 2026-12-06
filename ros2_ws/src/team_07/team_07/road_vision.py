import math
from dataclasses import dataclass

import cv2
import numpy as np

from .lane_vision import CAMERA_PITCH, LANE_WIDTH, detect_lane, lane_scan_rows
from .signal_state import UNKNOWN_SIGNAL, signal_center_x, signal_roi

MAX_LANE_CORRECTION = 0.12
CAUTION_WIDTH_FRACTION = 0.25
MAX_COMPARISON_AGE_NS = 150_000_000
MAX_CENTER_SHIFT_FRACTION = 0.35
STOP_LINE_PROBE_METRES = 0.60
MARKING_LOOKAHEAD_METRES = 18.0
MARKING_EXTENSION_METRES = 5.0
MARKING_LANE_MARGIN = 0.08
MARKING_ROW_SAMPLES = 96
CROSSWALK_LEFT_SUPPORT = 0.45
RED_PAVEMENT_MIN_COVERAGE = 0.55


@dataclass
class RoadView:
    correction: float
    lane_points: list
    signal: str
    lamp: tuple | None
    line_row: int | None
    bumper_distance: float | None
    mask: np.ndarray
    lane_mask: np.ndarray
    caution_mask: np.ndarray
    lane_candidates: np.ndarray
    lane_support: float
    stamp_ns: int | None
    red_pavement: bool | None = None
    crosswalk: bool | None = None
    signal_roi: tuple | None = None

    @property
    def lane_valid(self):
        return bool(self.lane_points)


def runs(mask):
    edges = np.flatnonzero(np.diff(mask.astype(np.int8), prepend=0, append=0))
    return edges.reshape(-1, 2)


def lane_regions(shape, points):
    lane = np.zeros(shape, np.uint8)
    caution = np.zeros(shape, np.uint8)
    if points:
        left, rows, right = np.asarray(points, dtype=np.int32).T
        margin = np.rint((right - left) * CAUTION_WIDTH_FRACTION).astype(np.int32)
        for area, lo, hi in ((lane, left, right), (caution, left - margin, right + margin)):
            polygon = np.vstack((np.column_stack((lo, rows)), np.column_stack((hi, rows))[::-1]))
            cv2.fillPoly(area, [polygon], 255)
        cv2.subtract(caution, lane, dst=caution)
    return lane, caution


def lane_jumped(points, previous, stamp_ns, shape):
    if not points or previous is None or previous.mask.shape != shape or not previous.lane_valid:
        return False
    if not stamp_ns or not previous.stamp_ns or not 0 < stamp_ns - previous.stamp_ns <= MAX_COMPARISON_AGE_NS:
        return False
    left, rows, right = np.asarray(points).T
    old_left, old_rows, old_right = np.asarray(previous.lane_points).T
    shared = (rows >= old_rows[0]) & (rows <= old_rows[-1])
    if np.count_nonzero(shared) < 2:
        return False
    old_center = np.interp(rows[shared], old_rows, (old_left + old_right) / 2)
    shift = (left[shared] + right[shared]) / 2 - old_center
    return np.median(np.abs(shift) / (right - left)[shared]) > MAX_CENTER_SHIFT_FRACTION


def stop_line_rows(white, neutral, rows, center, lane_width, probe_pixels):
    width = white.shape[1]
    columns = np.arange(width)
    left = np.where((columns < center[:, None]) & ~white, columns, -1).max(axis=1) + 1
    right = np.where((columns >= center[:, None]) & ~white, columns, width).min(axis=1)
    span = right - left
    crosses = (span >= 0.44 * lane_width) & (span <= 1.15 * lane_width)
    crosses &= (center - left >= 0.08 * lane_width) & (right - center >= 0.08 * lane_width)

    xs = np.rint(left[:, None] + span[:, None] * np.array([0.25, 0.50, 0.75])).astype(int)
    xs = np.clip(xs, 0, width - 1)
    above = np.maximum(0, rows - probe_pixels)
    below = np.minimum(neutral.shape[0] - 1, rows + probe_pixels)
    background = np.maximum(neutral[above[:, None], xs], neutral[below[:, None], xs])
    brighter = neutral[rows[:, None], xs].astype(np.int16) - background > 21
    return crosses & (np.count_nonzero(brighter, axis=1) >= 2)


def marking_edge(rows, lane_rows, edge):
    result = np.interp(rows, lane_rows, edge)
    samples = min(9, len(lane_rows))
    for index, sample in ((0, slice(samples)), (-1, slice(-samples, None))):
        outside = rows < lane_rows[index] if index == 0 else rows > lane_rows[index]
        local_rows = lane_rows[sample]
        centered = local_rows - local_rows.mean()
        slope = np.dot(centered, edge[sample]) / np.dot(centered, centered)
        result[outside] += slope * (rows[outside] - lane_rows[index])
    return result


def has_marked_segment(rows_mask, clearance, minimum, maximum=math.inf):
    return any(
        end - start >= 3 and minimum <= clearance[start] - clearance[end - 1] <= maximum
        for start, end in runs(rows_mask)
    )


def crosswalk_rows(white, first_fraction):
    stripe_rows, edges = np.nonzero(np.diff(white, axis=1, prepend=False, append=False))
    starts, ends = edges[::2], edges[1::2]
    widths = (ends - starts) / MARKING_ROW_SAMPLES
    keep = (widths >= 0.08) & (widths <= 0.32)
    starts, ends, widths, stripe_rows = starts[keep], ends[keep], widths[keep], stripe_rows[::2][keep]
    centers = first_fraction + (starts + ends - 1) / (2 * MARKING_ROW_SAMPLES)
    in_lane = centers >= MARKING_LANE_MARGIN
    gaps = (starts[1:] - ends[:-1]) / MARKING_ROW_SAMPLES
    similar = np.minimum(widths[1:], widths[:-1]) >= 0.55 * np.maximum(widths[1:], widths[:-1])
    matches = (stripe_rows[1:] == stripe_rows[:-1]) & (in_lane[1:] | in_lane[:-1])
    matches &= (gaps >= 0.06) & (gaps <= 0.34) & similar
    detected = np.zeros(white.shape[0], dtype=bool)
    detected[stripe_rows[1:][matches]] = True
    return detected


def road_markings(hsv, neutral, rows, clearance, lane_points):
    if not lane_points:
        return None, None
    left_edge, lane_rows, right_edge = np.asarray(lane_points).T
    left = marking_edge(rows, lane_rows, left_edge)
    right = marking_edge(rows, lane_rows, right_edge)
    width = right - left
    far, near = np.interp(lane_rows[[0, -1]], rows, clearance)
    visible = (clearance >= near - MARKING_EXTENSION_METRES)
    visible &= clearance <= min(far + MARKING_EXTENSION_METRES, MARKING_LOOKAHEAD_METRES)
    visible &= (width >= 16) & (left >= 0) & (right < hsv.shape[1])
    selected = np.flatnonzero(visible)
    if len(selected) < 3:
        return None, None

    fractions = np.arange(
        -round(CROSSWALK_LEFT_SUPPORT * MARKING_ROW_SAMPLES),
        round((1.0 - MARKING_LANE_MARGIN) * MARKING_ROW_SAMPLES),
    ) / MARKING_ROW_SAMPLES
    in_lane = fractions >= MARKING_LANE_MARGIN
    columns = np.rint(left[selected, None] + width[selected, None] * fractions).astype(int)
    hue, saturation, value = hsv[rows[selected, None], columns[:, in_lane]].transpose(2, 0, 1)
    red = ((hue <= 12) | (hue >= 170)) & (saturation >= 72) & (value >= 36)
    red_rows = np.zeros(len(rows), dtype=bool)
    red_rows[selected] = red.mean(axis=1) >= RED_PAVEMENT_MIN_COVERAGE

    levels = neutral[rows[selected, None], np.maximum(columns, 0)]
    background = np.median(levels[:, in_lane], axis=1, keepdims=True)
    bright = (columns >= 0) & (levels > np.maximum(60, background + 27))
    crossing_rows = np.zeros(len(rows), dtype=bool)
    crossing_rows[selected] = crosswalk_rows(bright, fractions[0])
    return (
        has_marked_segment(red_rows, clearance, 0.9),
        has_marked_segment(crossing_rows, clearance, 0.45, 5.0),
    )


def inspect_road(image, camera_k=None, *, detection=UNKNOWN_SIGNAL, stamp_ns=None, previous=None):
    height, width = image.shape[:2]
    fx, fy, cx, cy = width / 2, height * 2 / 3, width / 2, height / 2
    if camera_k is not None and np.isfinite(camera_k).all() and min(camera_k[0, 0], camera_k[1, 1]) > 0:
        fx, fy, cx, cy = camera_k[0, 0], camera_k[1, 1], camera_k[0, 2], camera_k[1, 2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = np.zeros((height, width), dtype=np.uint8)
    signal, lamp = detection
    lane_points, lane_candidates = detect_lane(hsv, fx, fy, cx, cy)
    if lane_jumped(lane_points, previous, stamp_ns, mask.shape):
        lane_points = []
    lane_mask, caution_mask = lane_regions(mask.shape, lane_points)
    top, bottom = int(height * 0.48), int(height * 0.97)
    road = hsv[top:bottom]
    neutral = np.where(hsv[:, :, 1] < 84, hsv[:, :, 2], 0)
    kernel_size = (max(3, round(width * 0.045) | 1), max(3, round(height * 0.10) | 1))
    contrast = cv2.morphologyEx(neutral, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size))
    white = (neutral[top:bottom] > 48) & (contrast[top:bottom] > 21)
    yellow = cv2.inRange(road, (17, 65, 55), (40, 255, 255)) != 0
    paint = white | yellow
    mask[top:bottom] = paint * 255

    rows = np.arange(top, bottom)
    ray = (rows - cy) / fy
    sine, cosine = math.sin(CAMERA_PITCH), math.cos(CAMERA_PITCH)
    depth = 1.2 / np.maximum(sine + ray * cosine, 0.001)
    clearance = depth * (cosine - ray * sine) + 1.4 - 2.05
    lane_width = fx * LANE_WIDTH / depth
    correction = 0.0
    support = 0.0
    center = np.full(len(rows), cx, dtype=float)
    if lane_points:
        lane_left, lane_rows, lane_right = np.asarray(lane_points).T
        mid = (lane_left + lane_right) / 2
        offset = np.median((cx - mid) / (lane_right - lane_left))
        correction = float(np.clip(offset * 0.55, -MAX_LANE_CORRECTION, MAX_LANE_CORRECTION))
        support = len(lane_points) / len(lane_scan_rows(height, fy, cy))
        observed = (rows >= lane_rows[0]) & (rows <= lane_rows[-1])
        center[observed] = np.interp(rows[observed], lane_rows, mid)
    probe_pixels = np.maximum(2, np.ceil(STOP_LINE_PROBE_METRES * fy * 1.2 / depth**2).astype(int))
    full = stop_line_rows(white, neutral, rows, center, lane_width, probe_pixels)
    line_row = distance = None
    for a, b in reversed(runs(full)):
        if a == 0 or clearance[a] - clearance[b - 1] > 0.95 or clearance[b - 1] > 18:
            continue
        line_row = int(rows[b - 1])
        distance = float(clearance[b - 1])
        break
    red_pavement, crosswalk = road_markings(hsv, neutral, rows, clearance, lane_points)
    return RoadView(correction, lane_points, signal, lamp, line_row, distance, mask,
                    lane_mask, caution_mask, lane_candidates, support, stamp_ns, red_pavement, crosswalk,
                    signal_roi(width, height, signal_center_x(width, camera_k)))


def processing_view(image, view, speed, steering, waiting):
    camera = image.copy()
    if view.lane_valid:
        regions = camera.copy()
        regions[view.caution_mask != 0] = (0, 180, 255)
        regions[view.lane_mask != 0] = (65, 205, 70)
        cv2.addWeighted(regions, 0.32, camera, 0.68, 0, dst=camera)
        left, rows, right = np.asarray(view.lane_points, dtype=np.int32).T
        for edge in (left, right):
            cv2.polylines(camera, [np.column_stack((edge, rows))], False, (255, 220, 40), 2)
    if view.line_row is not None:
        y = view.line_row
        cv2.line(camera, (camera.shape[1] // 3, y), (2 * camera.shape[1] // 3, y), (0, 120, 255), 2)
    if view.signal_roi is not None:
        x1, y1, x2, y2 = view.signal_roi
        cv2.rectangle(camera, (x1, y1), (x2, y2), (205, 150, 235), 1)
        cv2.putText(camera, "signal ROI", (x1 + 4, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (205, 150, 235), 1, cv2.LINE_AA)
    if view.lamp is not None:
        x, y, w, h, _ = view.lamp
        cv2.rectangle(camera, (x, y), (x + w, y + h), (255, 255, 255), 2)
    stages = cv2.cvtColor(view.mask, cv2.COLOR_GRAY2BGR)
    stages[view.lane_candidates != 0] = (255, 220, 40)
    line = "--" if view.bumper_distance is None else f"{view.bumper_distance:.1f} m"
    lane = f"lane paired | row support {view.lane_support:.0%}" if view.lane_valid else "lane unknown"
    marking_status = {None: "unknown", True: "seen", False: "--"}
    labels = ["paint / cyan: lane candidates", lane, "green: lane | amber: caution",
              f"signal {view.signal}   line {line}",
              f"red pavement {marking_status[view.red_pavement]} | crosswalk {marking_status[view.crosswalk]}",
              f"speed {speed:.2f} m/s   steer {steering:+.2f} rad",
              "waiting for green" if waiting else "camera lane control"]
    if view.stamp_ns:
        labels.append(f"camera {view.stamp_ns / 1e9:.3f} s")
    for y, label in enumerate(labels, start=1):
        cv2.putText(stages, label, (8, 24 * y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 210, 255), 1, cv2.LINE_AA)
    return np.hstack((camera, stages))
