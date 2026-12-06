import math

import cv2
import numpy as np


def warm_lamp_color(tones, center, height, width):
    lower, median = np.percentile(tones, (25, 50))
    if median <= 9:
        return "red"
    if median >= 23:
        return "yellow"
    if max(height, width) >= 1.5 * min(height, width):
        position = (center[0] + 0.5) / width if width > height else (center[1] + 0.5) / height
        offset = abs(position - 0.5)
        if offset <= 0.145:
            return "yellow"
        if offset >= 0.15 and median <= 21 and lower <= 16:
            return "red"
        return "unknown"
    return "yellow" if median >= 16 else "unknown"


def classify_signal_color(image_bgr, xyxy):
    if not all(math.isfinite(coordinate) for coordinate in xyxy):
        return "unknown"
    image_height, image_width = image_bgr.shape[:2]
    x1, y1, x2, y2 = np.clip(np.ceil(xyxy), 0, (image_width, image_height, image_width, image_height)).astype(int)
    crop = image_bgr[y1:y2, x1:x2]
    height, width = crop.shape[:2]
    short_side = min(height, width)
    if short_side < 2 or max(height, width) < 4:
        return "unknown"

    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    background = np.percentile(value, 25)
    brightness_delta = value.astype(np.float32) - background
    if value.max() < 118 or brightness_delta.max() < 24:
        return "unknown"

    blue, green, red = cv2.split(crop.astype(np.float32))
    signed_hue = hue.astype(np.int16)
    signed_hue[signed_hue >= 165] -= 180
    families = (
        ("red", (signed_hue >= -16) & (signed_hue <= 10), red - green),
        ("warm", (signed_hue >= -16) & (signed_hue <= 38), red - blue),
        ("green", (hue >= 38) & (hue <= 104), green - red),
    )
    bright = (saturation > 40) & (value >= 92) & (brightness_delta >= max(12, (140 - background) * 0.20))
    luminance = 0.65 * np.maximum(brightness_delta, 0)
    saturation_weight = np.minimum(1, saturation / 90.0)
    min_area = max(2, math.ceil(0.009 * short_side ** 2))
    full_weight_area = max(2, 0.065 * short_side ** 2)
    scores = {}
    for family, hue_range, channel_difference in families:
        color_delta = np.maximum(channel_difference - np.percentile(channel_difference, 30), 0)
        strength = (luminance + 0.70 * color_delta) * saturation_weight
        strength[~(hue_range & bright & (channel_difference > 20))] = 0
        mask = (strength >= max(28, strength.max() * 0.50)).astype(np.uint8)
        _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
        for index, (_, _, lamp_width, lamp_height, area) in enumerate(stats[1:], 1):
            if not min_area <= area <= 0.80 * height * width:
                continue
            if max(lamp_width, lamp_height) > min(1.7 * short_side, 4.3 * min(lamp_width, lamp_height)):
                continue
            region = labels == index
            score = np.percentile(strength[region], 80) * math.sqrt(min(1.0, area / full_weight_area))
            if score < 57 or (family == "green" and np.median(channel_difference[region]) < 50):
                continue
            color = warm_lamp_color(signed_hue[region], centers[index], height, width) if family == "warm" else family
            scores[color] = max(score, scores.get(color, 0))

    if not scores:
        return "unknown"
    strongest = max(scores, key=scores.get)
    if any(score >= 0.76 * scores[strongest] for color, score in scores.items() if color != strongest):
        return "unknown"
    return strongest
