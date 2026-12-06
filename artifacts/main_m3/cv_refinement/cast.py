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


def refine_warm_color(result, hue, saturation, value, scores, warm, second_warm_score, red):
    if result == "green" or warm is None:
        return result
    warm_score, region, strength, stats, index = warm
    height, width = value.shape
    short_side = min(height, width)
    if short_side >= 3 and max(height, width) >= 1.5 * short_side:
        margin = max(1, short_side // 4)
        across_housing = region if width < height else region.T
        if not across_housing[:, margin:-margin].any():
            return "unknown"
    if scores.get("green", 0) >= 0.76 * warm_score or second_warm_score >= 0.80 * warm_score:
        return result
    lamp_width, lamp_height = stats[index, 2:4]
    if height >= 10 and width >= 1.5 * height and lamp_height >= max(2 * lamp_width, 0.40 * height):
        stroke_widths, stroke_heights = stats[1:, 2:4].T
        if np.count_nonzero((stroke_heights >= 0.65 * lamp_height) & (stroke_heights >= 2 * stroke_widths)) >= 2:
            return "unknown"
    smooth = 0.67 * strength + 0.33 * cv2.GaussianBlur(strength, (3, 3), 0)
    _, _, _, (x, y) = cv2.minMaxLoc(smooth, mask=region.astype(np.uint8))
    yy, xx = np.ogrid[:height, :width]
    distance = np.hypot(yy - y, xx - x)
    core = distance <= max(1.42, 0.24 * short_side)
    disk = distance <= max(2, 0.57 * short_side)
    ring = disk & ~core
    brightness = np.percentile(value[core], 80)
    if not ring.any() or brightness - np.median(value[ring]) < 30:
        return result

    bright = disk & (hue >= -16) & (hue <= 38) & (saturation >= 50) & (value >= max(92, 0.65 * brightness))
    tones = hue[core & bright & (value >= np.percentile(value[core], 60))]
    upper_hue = np.percentile(tones, 75) if tones.size else 38
    reds = bright & (hue <= 10)
    red_fraction = np.count_nonzero(reds) / max(1, np.count_nonzero(bright))
    red_value = np.percentile(value[reds], 80) if reds.any() else 0
    amber_values = value[core & bright & (hue >= 15)]
    amber_value = np.percentile(amber_values, 80) if amber_values.size else 0
    red_score, red_x, red_y = red
    near_red = math.hypot(x - red_x, y - red_y) <= 0.65 * short_side
    offset = abs(((x + 0.5) / width if width > height else (y + 0.5) / height) - 0.5)
    elongated = max(width, height) >= 1.5 * short_side

    red_rim = elongated and offset >= 0.13 and red_fraction >= 0.17 and upper_hue <= 28
    red_core = near_red and red_score >= 0.60 * warm_score and red_fraction >= 0.28 and upper_hue <= 21
    if result != "red" and (red_rim or (red_core and red_value >= max(128, amber_value))):
        return "red"
    center_amber = offset <= 0.13 and red_fraction <= 0.26 and amber_values.size >= 0.25 * np.count_nonzero(core)
    clear_amber = red_fraction <= 0.12 and amber_values.size >= 0.50 * np.count_nonzero(core)
    if (result != "yellow" and (near_red or red_score <= 0.55 * warm_score)
            and amber_values.size >= 2 and amber_value >= max(165, red_value + 30)
            and (center_amber or (clear_amber and (width > height or not elongated)))):
        return "yellow"
    return result


def read_lit_regions(crop, original=None):
    height, width = crop.shape[:2]
    short_side = min(height, width)
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    background = np.percentile(value, 25)
    brightness_delta = value.astype(np.float32) - background
    if value.max() < 118 or brightness_delta.max() < 24:
        return None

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
    reliable_green = False
    warm = None
    second_warm_score = 0
    red_peak = (0, math.inf, math.inf)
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
            if score > scores.get(color, 0):
                scores[color] = score
                if color == "green":
                    interior = np.count_nonzero(region[1:-1, 1:-1])
                    reliable_green = interior > 0.20 * area and np.median(hue[region]) >= 48
            if family == "warm":
                if warm is None or score > warm[0]:
                    second_warm_score = warm[0] if warm is not None else 0
                    warm = (score, region, strength, stats, index)
                else:
                    second_warm_score = max(second_warm_score, score)
            elif family == "red" and score > red_peak[0]:
                red_peak = (score, *centers[index])

    if not scores:
        return None
    strongest = max(scores, key=scores.get)
    if any(score >= 0.76 * scores[strongest] for color, score in scores.items() if color != strongest):
        strongest = "unknown"
    if strongest == "green" and not reliable_green:
        return "unknown"
    color = refine_warm_color(strongest, signed_hue, saturation, value, scores, warm, second_warm_score, red_peak)
    if warm is not None and color in ("red", "yellow"):
        region = warm[1]
        if color == "yellow" and np.median(signed_hue[region]) > 31 and np.median(saturation[region]) < 140:
            return "unknown"
        if original is not None:
            pixels = original[region].astype(np.int16)
            if np.median(pixels[:, 2] - pixels[:, 0]) < 24:
                return "unknown"
    return color


def read_dim_lamp(crop):
    if min(crop.shape[:2]) > 15:
        return "unknown"
    blue, green, red = cv2.split(crop.astype(np.float32))
    value = np.maximum.reduce([blue, green, red])
    peak = np.partition(value.ravel(), -2)[-2]
    background = np.percentile(value, 25)
    if not (32 <= peak <= 160 and peak - background >= 14 and peak >= 1.5 * (background + 1)):
        return "unknown"
    first_gain = min(3.2, 200 / peak)
    color = read_lit_regions(cv2.convertScaleAbs(crop, alpha=first_gain), crop)
    if color is None or color == "unknown":
        return "unknown"
    second_gain = min(3.5, 230 / peak)
    if read_lit_regions(cv2.convertScaleAbs(crop, alpha=second_gain), crop) != color:
        return "unknown"
    if color == "green":
        bright = value - background >= max(16, 0.45 * (peak - background))
        green_core = (green - red >= max(30, 0.45 * peak)) & (green >= 0.9 * blue) & bright
        if min(crop.shape[:2]) < 4 or not green_core[1:-1, 1:-1].any() or np.count_nonzero(green_core) < 2:
            return "unknown"
    return color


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

    state = read_lit_regions(crop)
    return read_dim_lamp(crop) if state is None else state
