import math

import cv2
import numpy as np


MIN_LAMP_BRIGHTNESS = 135
MIN_LAMP_SATURATION = 86
MIN_LAMP_CONTRAST = 35
COMPETING_LAMP_AREA_RATIO = 0.50


def warm_lamp_color(hue, component, center):
    tones = hue[component].astype(np.int16)
    tones[tones >= 170] -= 180
    lower, median = np.percentile(tones, (25, 50))
    if median <= 9:
        return "red"
    if median >= 23:
        return "yellow"
    height, width = component.shape
    if max(height, width) >= 1.6 * min(height, width):
        position = (center[0] + 0.5) / width if width > height else (center[1] + 0.5) / height
        if abs(position - 0.5) <= 0.15:
            return "yellow"
        if abs(position - 0.5) >= 0.18:
            return "red" if median <= 20 and lower <= 14 else "unknown"
    return "yellow" if median >= 16 else "unknown"


def classify_signal_color(image_bgr, xyxy):
    if not all(math.isfinite(coordinate) for coordinate in xyxy):
        return "unknown"
    height, width = image_bgr.shape[:2]
    x1, y1, x2, y2 = np.clip(np.ceil(xyxy), 0, (width, height, width, height)).astype(int)
    crop = image_bgr[y1:y2, x1:x2]
    short_side = min(crop.shape[:2])
    if short_side < 4:
        return "unknown"

    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    background = np.percentile(value, 35)
    bright = (saturation >= MIN_LAMP_SATURATION) & (
        value >= max(MIN_LAMP_BRIGHTNESS, background + MIN_LAMP_CONTRAST)
    )
    hue_masks = {"warm": (hue <= 38) | (hue >= 170), "green": (hue >= 39) & (hue <= 94)}
    min_area = max(2, math.ceil(0.025 * short_side ** 2))
    max_area = 0.45 * value.size
    areas = {}
    for family, hue_mask in hue_masks.items():
        mask = (hue_mask & bright).astype(np.uint8)
        _, components, stats, centers = cv2.connectedComponentsWithStats(mask)
        for index, (_, _, lamp_width, lamp_height, area) in enumerate(stats[1:], start=1):
            longest = max(lamp_width, lamp_height)
            shortest = min(lamp_width, lamp_height)
            if min_area <= area <= max_area and longest <= min(1.3 * short_side, 2.5 * shortest):
                color = warm_lamp_color(hue, components == index, centers[index]) if family == "warm" else "green"
                areas[color] = max(area, areas.get(color, 0))

    if not areas:
        return "unknown"
    strongest = max(areas, key=areas.get)
    if any(area >= COMPETING_LAMP_AREA_RATIO * areas[strongest] for color, area in areas.items() if color != strongest):
        return "unknown"
    return strongest
