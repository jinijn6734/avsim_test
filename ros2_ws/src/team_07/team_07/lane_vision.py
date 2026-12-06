import math

import cv2
import numpy as np


CAMERA_PITCH = math.radians(5)
LANE_WIDTH = 3.75


def lane_scan_rows(height, fy, cy):
    first = max(0, math.ceil(cy + fy * (0.045 - math.sin(CAMERA_PITCH)) / math.cos(CAMERA_PITCH)))
    last = min(height - 1, int(height * 0.87))
    return np.arange(first, last + 1, max(1, round(height / 160)), dtype=int)


def stripe_runs(mask, expected):
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)
    widths = edges[:, 1] - edges[:, 0]
    thin = (widths >= max(1, round(expected * 0.009))) & (widths <= expected * 0.055 + 1)
    return edges[thin]


def median_interior(value, left, right):
    fractions = np.array([-0.20, -0.16, -0.12, 0.20, 0.35, 0.50, 0.65, 0.80, 1.12, 1.16, 1.20])
    sample_x = np.rint(left[:, None] + (right - left)[:, None] * fractions).astype(int)
    sides_visible = (sample_x[:, 0] >= 0) & (sample_x[:, -1] < len(value))
    samples = value[np.clip(sample_x, 0, len(value) - 1)]
    inside = np.median(samples[:, 3:8], axis=1)
    outside = np.maximum(np.median(samples[:, :3], axis=1), np.median(samples[:, 8:], axis=1))
    return sides_visible & (inside > outside + 45)


def lane_pairs(hsv_row, expected, cx):
    hue, saturation, value = hsv_row.T
    kernel = max(5, round(expected * 0.086) | 1)
    ridge = cv2.morphologyEx(value[None, :], cv2.MORPH_TOPHAT, np.ones((1, kernel), dtype=np.uint8))[0]
    yellow = (hue >= 17) & (hue <= 39) & (saturation >= 70) & (value >= 38)
    white = (saturation < 78) & (value >= 35) & (ridge >= 12) & ~yellow
    white_runs = stripe_runs(white, expected)
    yellow_runs = stripe_runs(yellow, expected)

    white_x = np.rint((white_runs.sum(axis=1) - 1) * 0.5).astype(int)
    margin = max(1, round(expected * 0.012))
    offsets = np.arange(margin, 2 * margin)
    left_background = value[np.clip(white_runs[:, :1] - offsets, 0, len(value) - 1)].mean(axis=1)
    right_background = value[np.clip(white_runs[:, 1:] + offsets, 0, len(value) - 1)].mean(axis=1)
    left_paint = left_background - right_background <= 25 + 0.25 * right_background
    right_paint = right_background - left_background <= 25 + 0.25 * left_background
    yellow_x = np.rint((yellow_runs.sum(axis=1) - 1) * 0.5).astype(int)
    inner_yellow = np.r_[np.diff(yellow_x) >= expected * 0.10, True][:len(yellow_x)]
    yellow_x = yellow_x[inner_yellow]
    left_x = np.r_[yellow_x, white_x[left_paint]]
    right_x = white_x[right_paint]
    lane_width = (right_x[None, :] - left_x[:, None]) / expected
    center = (right_x[None, :] + left_x[:, None]) * 0.5
    eligible = (lane_width >= 0.43) & (lane_width <= 1.15)
    eligible &= np.abs(center - cx) <= 0.62 * lane_width * expected
    yellow_before_right = np.searchsorted(yellow_x, right_x)
    yellow_before_left = np.searchsorted(yellow_x, white_x[left_paint], side="right")
    eligible[len(yellow_x):] &= yellow_before_right[None, :] <= yellow_before_left[:, None]
    left_index, right_index = np.nonzero(eligible)
    is_yellow = left_index < len(yellow_x)
    white_pair = ~is_yellow
    keep = is_yellow.copy()
    keep[white_pair] = ~median_interior(value, left_x[left_index[white_pair]], right_x[right_index[white_pair]])
    left_index, right_index, is_yellow = left_index[keep], right_index[keep], is_yellow[keep]
    widths = lane_width[left_index, right_index]
    pair_center = center[left_index, right_index]
    white_strength = np.minimum(ridge[white_x], 85) / 85
    left_strength = np.r_[np.ones(len(yellow_x)), white_strength[left_paint]]
    right_strength = white_strength[right_paint]
    quality = (1.0 + 0.25 * is_yellow + 0.20 * (left_strength[left_index] + right_strength[right_index])
               - 0.55 * np.abs(widths - 0.56) - 0.32 * np.abs(pair_center - cx) / expected)
    pairs = np.column_stack((left_x[left_index], right_x[right_index]))
    if len(pairs) > 32:
        strongest = np.argpartition(quality, -32)[-32:]
        pairs, quality, is_yellow = pairs[strongest], quality[strongest], is_yellow[strongest]
    return pairs, quality, is_yellow, np.vstack((white_runs, yellow_runs[inner_yellow]))


def detect_lane(hsv, fx, fy, cx, cy):
    height, width = hsv.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    rows = lane_scan_rows(height, fy, cy)
    if len(rows) < 5:
        return [], mask

    expected_widths = (math.sin(CAMERA_PITCH) + (rows - cy) / fy * math.cos(CAMERA_PITCH)) * (fx * LANE_WIDTH / 1.2)
    pairs_by_row = []
    scores_by_row = []
    links_by_row = []
    yellow_by_row = []
    endpoints = []
    for index, (y, expected) in enumerate(zip(rows, expected_widths)):
        pairs, local_scores, is_yellow, stripes = lane_pairs(hsv[y], expected, cx)
        for start, end in stripes:
            mask[y, start:end] = 255
        scores = local_scores.copy()
        links = np.full((len(pairs), 2), -1, dtype=int)
        for previous in range(max(0, index - 2), index):
            earlier = pairs_by_row[previous]
            if not len(earlier) or not len(pairs):
                continue
            dy = y - rows[previous]
            change = pairs[:, None, :] - earlier[None, :, :]
            drift = np.max(np.abs(change), axis=2) / dy
            widths = pairs[:, 1] - pairs[:, 0]
            earlier_widths = earlier[:, 1] - earlier[:, 0]
            projected = earlier_widths * expected / expected_widths[previous]
            width_error = np.abs(widths[:, None] - projected[None, :])
            allowed = (drift <= 2.9) & (width_error <= 5 * width / 640 + 0.045 * widths[:, None])
            continuation = scores_by_row[previous][None, :] - 0.11 * drift - 0.65 * (index - previous - 1)
            continuation = np.where(allowed, continuation, -np.inf)
            best = np.argmax(continuation, axis=1)
            scores_with_link = local_scores + continuation[np.arange(len(pairs)), best]
            better = scores_with_link > scores
            scores[better] = scores_with_link[better]
            links[better, 0] = previous
            links[better, 1] = best[better]
        pairs_by_row.append(pairs)
        scores_by_row.append(scores)
        links_by_row.append(links)
        yellow_by_row.append(is_yellow)
        endpoints.extend((score, index, pair_index) for pair_index, score in enumerate(scores) if score > 5.0)

    for _, index, pair_index in sorted(endpoints, reverse=True):
        points = []
        yellow_count = 0
        while index >= 0:
            left, right = pairs_by_row[index][pair_index]
            points.append((int(left), int(rows[index]), int(right)))
            yellow_count += int(yellow_by_row[index][pair_index])
            index, pair_index = links_by_row[index][pair_index]
        minimum_span = height * (0.025 if yellow_count >= 5 else 0.072)
        span = points[0][1] - points[-1][1]
        scan_count = span / (rows[1] - rows[0]) + 1
        centered = sum(left <= cx <= right for left, _, right in points[:3]) >= 2
        if len(points) >= 5 and span >= minimum_span and len(points) >= 0.75 * scan_count and centered:
            return points[::-1], mask
    return [], mask
