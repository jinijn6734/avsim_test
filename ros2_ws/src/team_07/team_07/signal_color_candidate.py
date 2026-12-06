import math

import cv2
import numpy as np

from .signal_color import classify_signal_color as classify_bright_lamps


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


def has_competing_warm_spot(crop, green_region):
    height, width = green_region.shape
    short = min(height, width)
    if short < 4 or max(height, width) > 1.7 * short:
        return False
    ys, xs = np.nonzero(green_region)
    cx, cy = xs.mean(), ys.mean()
    x_fraction, y_fraction = (cx + 0.5) / width, (cy + 0.5) / height
    near_edge = min(x_fraction, 1 - x_fraction, y_fraction, 1 - y_fraction) <= 0.23
    touches_edge = xs.min() == 0 or ys.min() == 0 or xs.max() == width - 1 or ys.max() == height - 1
    if not (touches_edge and near_edge):
        return False

    blue, green, red = cv2.split(crop.astype(np.int16))
    difference = red - green
    warm = (difference >= max(28, np.percentile(difference, 35) + 24)) & (red >= blue - 12) & (red >= 85)
    if np.count_nonzero(warm[1:-1, 1:-1]) < 2:
        return False
    _, labels, stats, centers = cv2.connectedComponentsWithStats(warm.astype(np.uint8))
    for index, area in enumerate(stats[1:, cv2.CC_STAT_AREA], 1):
        if not max(2, 0.017 * short ** 2) <= area <= 0.45 * height * width:
            continue
        if math.hypot(centers[index][0] - cx, centers[index][1] - cy) < 0.38 * short:
            continue
        region = labels == index
        if region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any():
            continue
        background = red[~(region | green_region)]
        if background.size and np.percentile(red[region], 80) >= max(112, np.median(background) + 30):
            return True
    return False


def green_has_luminance_peak(crop, region):
    blue, green, _ = np.median(crop[region], axis=0)
    if green >= 160 or blue > 0.10 * green:
        return True

    ys, xs = np.nonzero(region)
    radius = math.sqrt(len(xs) / math.pi)
    inner, outer = max(1.5, 1.1 * radius), max(3.5, 2.5 * radius)
    cx, cy = xs.mean(), ys.mean()
    height, width = region.shape
    left, right = max(0, math.floor(cx - outer)), min(width, math.ceil(cx + outer) + 1)
    top, bottom = max(0, math.floor(cy - outer)), min(height, math.ceil(cy + outer) + 1)
    window = np.s_[top:bottom, left:right]
    yy, xx = np.ogrid[top:bottom, left:right]
    distance = np.hypot(xx - cx, yy - cy)
    ring = (distance >= inner) & (distance <= outer) & ~region[window]
    if np.count_nonzero(ring) < 2:
        return True
    luminance = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return np.percentile(luminance[region], 80) > np.percentile(luminance[window][ring], 80) + 8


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
    green_region = None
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
                    green_region = region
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
    if strongest == "green":
        raw = crop if original is None else original
        if not reliable_green or has_competing_warm_spot(raw, green_region) or not green_has_luminance_peak(raw, green_region):
            return "unknown"
    color = refine_warm_color(strongest, signed_hue, saturation, value, scores, warm, second_warm_score, red_peak)
    if warm is not None and color in ("red", "yellow"):
        region = warm[1]
        if 2 * np.count_nonzero(region[1:-1, 1:-1]) <= np.count_nonzero(region):
            ys, xs = np.nonzero(region)
            cx, cy = (xs.mean() + 0.5) / width, (ys.mean() + 0.5) / height
            raw = crop if original is None else original
            if min(cx, cy, 1 - cx, 1 - cy) < 0.10 and np.median(raw[:, :, 2][region]) < 140:
                return "unknown"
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


def lamp_centers_in_dark_housing(mask, value, min_area):
    height, width = mask.shape
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    lamps = []
    for index, (x, y, lamp_width, lamp_height, area) in enumerate(stats[1:], 1):
        if not min_area <= area <= 0.65 * height ** 2 or lamp_width > 1.25 * height:
            continue
        cx, cy = centers[index]
        radius = math.sqrt(area / math.pi)
        outer = max(3, 2.5 * radius)
        left, right = max(0, math.floor(cx - outer)), min(width, math.ceil(cx + outer) + 1)
        top, bottom = max(0, math.floor(cy - outer)), min(height, math.ceil(cy + outer) + 1)
        yy, xx = np.ogrid[top:bottom, left:right]
        distance = np.hypot(xx - cx, yy - cy)
        ring = (distance >= max(1.5, 1.15 * radius)) & (distance <= outer)
        ring &= labels[top:bottom, left:right] != index
        component = labels[y:y + lamp_height, x:x + lamp_width] == index
        intensity = np.median(value[y:y + lamp_height, x:x + lamp_width][component])
        dark = value[top:bottom, left:right] <= min(150, intensity - 35)
        if np.count_nonzero(ring & dark) > 0.65 * np.count_nonzero(ring):
            lamps.append((cx, cy))
    return lamps


def has_opposing_lights(crop):
    height, width = crop.shape[:2]
    if height < 5 or width < 1.5 * height:
        return False
    blue, green, red = cv2.split(crop.astype(np.int16))
    value = np.maximum.reduce((blue, green, red))
    bright = value >= max(135, np.percentile(value, 35) + 55)
    red_mask = bright & (red - np.maximum(green, blue) >= 52)
    green_mask = bright & (green - red >= 65) & (green >= 0.87 * blue)
    min_area = max(2, 0.022 * height ** 2)
    if min(np.count_nonzero(red_mask), np.count_nonzero(green_mask)) < min_area:
        return False
    red_centers = lamp_centers_in_dark_housing(red_mask, value, min_area)
    green_centers = lamp_centers_in_dark_housing(green_mask, value, min_area)
    return any(abs(rx - gx) > 0.61 * height and abs(ry - gy) < 0.35 * height
               for rx, ry in red_centers for gx, gy in green_centers)


def has_red_halo(crop):
    height, width = crop.shape[:2]
    short = min(height, width)
    if short < 4 or max(height, width) > 3 * short:
        return False
    blue, green, red = cv2.split(crop.astype(np.float32))
    if red.max() < 180 or np.count_nonzero((green - red > 35) & (green > 100)) >= 2:
        return False

    warm = (red >= green) & (red - blue >= 28)
    strength = np.where(warm, 0.65 * red + 0.35 * green, 0)
    y, x = np.unravel_index(cv2.GaussianBlur(strength, (3, 3), 0).argmax(), strength.shape)
    yy, xx = np.ogrid[:height, :width]
    distance = np.hypot(yy - y, xx - x)
    core = distance <= max(1.45, 0.26 * short)
    outside = distance >= max(2, 0.62 * short)
    core_red = np.percentile(red[core], 80)
    if core_red < 180 or not outside.any():
        return False
    red_bg, green_bg, blue_bg = (np.percentile(channel[outside], 35) for channel in (red, green, blue))
    if core_red - red_bg < 45:
        return False

    ring = (distance >= max(1.1, 0.16 * short)) & (distance <= max(2.3, 0.65 * short))
    ring &= warm & (red >= max(75, red_bg + 26)) & (red < 248)
    if np.count_nonzero(ring) < 3:
        return False
    red_green = (red - green) - max(red_bg - green_bg, 0)
    red_blue = (red - blue) - max(red_bg - blue_bg, 0)
    red_rim = ring & (red - blue >= 40) & (red_green >= max(35, 0.21 * (red[core].max() - red_bg)))
    red_rim &= red_green >= 0.80 * np.maximum(red_blue, 1)
    rows, columns = np.nonzero(red_rim)
    if len(rows) < max(3, 0.50 * np.count_nonzero(ring)):
        return False
    radii = distance[red_rim]
    direction_x = np.mean((columns - x) / radii)
    direction_y = np.mean((rows - y) / radii)
    return math.hypot(direction_x, direction_y) <= 0.67


def read_warm_chamber(crop, initial):
    height, width = crop.shape[:2]
    short, long = sorted((height, width))
    if short < 3 or not 1.85 * short <= long <= 4.5 * short:
        return initial
    upright = crop if height > width else crop.transpose(1, 0, 2)
    _, green, red = cv2.split(upright.astype(np.int16))
    if np.count_nonzero((green - red >= 50) & (green > 120)) >= 2:
        return initial
    interpolation = cv2.INTER_AREA if short >= 9 else cv2.INTER_LINEAR
    cells = cv2.resize(upright, (9, 27), interpolation=interpolation).astype(np.float32).reshape(3, 9, 9, 3)
    lamps = []
    for index, cell in enumerate(cells):
        others = np.maximum(cells[(index + 1) % 3], cells[(index + 2) % 3])
        delta = cell - others
        b, g, r = cv2.split(cell)
        strength = np.maximum(delta[:, :, 2], delta[:, :, 1]) + 0.5 * np.maximum.reduce((r - b, g - r, r - g))
        y, x = np.unravel_index(strength[1:8, 2:7].argmax(), (7, 5))
        center = np.s_[y:y + 3, x + 1:x + 4]
        channels = np.median(cell[center], axis=(0, 1))
        contrast = np.median(delta[center], axis=(0, 1))
        lamps.append((float(contrast.max()), index, channels, contrast))
    lamps.sort(key=lambda light: light[0], reverse=True)
    peak, slot, (b, g, r), (db, dg, dr) = lamps[0]
    if short > 15 and r < 118:
        return initial
    if peak < max(40, 2 * lamps[1][0]) or r - b < max(16, 0.16 * r) or dr - db < 14 or dr < 15 or r < g - 2:
        return initial
    amber = min(g - b, dg - db) >= 11 and g >= 0.4 * r and g - b >= 0.35 * (r - b)
    if slot == 1 and initial == "unknown" and amber:
        return "yellow"
    if r - g >= 7 and (slot == 0 or (width > height and slot == 2)):
        return "red"
    return initial


def local_emitter_state(crop):
    height, width = crop.shape[:2]
    short = min(height, width)
    if short < 7:
        return "unknown"
    if short > 56:
        scale = 56 / short
        crop = cv2.resize(crop, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
        height, width = crop.shape[:2]
        short = 56
    smooth = cv2.GaussianBlur(crop.astype(np.float32), (3, 3), 0.65, borderType=cv2.BORDER_REPLICATE)
    broad = cv2.GaussianBlur(smooth, (0, 0), max(1.6, 0.23 * short), borderType=cv2.BORDER_REPLICATE)
    blue, green, red = cv2.split(smooth)
    _, delta_green, delta_red = cv2.split(smooth - broad)
    warm_excess = (red - blue) - 0.5 * (broad[:, :, 2] - broad[:, :, 0])
    warm = np.sqrt(np.maximum(warm_excess, 0) * np.maximum(delta_red, 0))
    warm[(red < 0.97 * green) | (red - blue < 8)] = 0
    cyan_excess = (green - red) - 0.5 * (broad[:, :, 1] - broad[:, :, 2])
    cyan = np.sqrt(np.maximum(cyan_excess, 0) * np.maximum(delta_green, 0))
    cyan[(green < 0.82 * blue) | (green - red < 12)] = 0
    warm_peak, cyan_peak = warm.max(), cyan.max()
    if warm_peak >= max(20, 1.4 * cyan_peak):
        strength, peak, is_cyan = warm, warm_peak, False
    elif cyan_peak >= max(20, 1.75 * warm_peak):
        strength, peak, is_cyan = cyan, cyan_peak, True
    else:
        return "unknown"

    y, x = np.unravel_index(strength.argmax(), strength.shape)
    _, labels, stats, centers = cv2.connectedComponentsWithStats((strength >= 0.56 * peak).astype(np.uint8))
    index = labels[y, x]
    _, _, lamp_w, lamp_h, area = stats[index]
    if not 3 <= area <= 0.35 * height * width or max(lamp_w, lamp_h) > 3.2 * min(lamp_w, lamp_h):
        return "unknown"
    region = labels == index
    low, high = np.percentile(crop[region], (20, 80), axis=0)
    if np.max(high - low) < 5:
        return "unknown"
    radius = max(1.2, math.sqrt(area / math.pi))
    cx, cy = centers[index]
    if min(cx + 0.5, width - cx - 0.5, cy + 0.5, height - cy - 0.5) < 0.75 * radius:
        return "unknown"
    yy, xx = np.ogrid[:height, :width]
    distance = np.hypot(yy - y, xx - x)
    ring = (distance >= max(1.6, 1.6 * radius)) & (distance <= max(4, 3.5 * radius)) & ~region
    if np.count_nonzero(ring) < 4:
        return "unknown"
    b, g, r = np.median(smooth[region], axis=0)
    bg = np.median(smooth[ring], axis=0)
    db, dg, dr = (b, g, r) - bg
    if is_cyan:
        if (min(g, b) - r < 14 or g - r < max(30, 0.28 * g) or dg - dr < 25 or dg < 26
                or g < 0.85 * b or 0.299 * dr + 0.587 * dg + 0.114 * db < 23):
            return "unknown"
        if has_competing_warm_spot(crop, region) or not green_has_luminance_peak(crop, region):
            return "unknown"
        return "green"

    if r - b < 20 or dr - db < 18 or dr < 22:
        return "unknown"
    rim = (distance < max(2, 2.4 * radius)) & (red >= max(35, bg[2] + 13))
    rim &= (red - blue >= 15) & (red < 245) & (red >= green - 3)
    if np.count_nonzero(rim) < 2:
        return "unknown"
    rim_red = np.median((red[rim] - green[rim]) / np.maximum(1, red[rim] - blue[rim]))
    raw_ratio = (g - b) / (r - b)
    relative_ratio = (dg - db) / (dr - db)
    if raw_ratio <= 0.26 and relative_ratio <= 0.30 and rim_red >= 0.65:
        return "red"
    if (0.39 <= raw_ratio <= 1.06 and relative_ratio >= 0.42 and dg >= 16 and rim_red <= 0.63
            and b <= 0.65 * g and db <= 0.45 * min(dr, dg) and (r < 235 or rim_red < 0.48)):
        return "yellow"
    return "unknown"


def clipped_lamp_color(crop):
    height, width = crop.shape[:2]
    if width < 1.5 * height:
        return "unknown"
    blue, green, red = cv2.split(crop.astype(np.int16))
    if np.median(np.maximum.reduce((blue, green, red))) > 90:
        return "unknown"
    red_light = (red >= 200) & (red - green >= 75) & (red - blue >= 75)
    red_light &= green - blue <= 0.35 * (red - blue)
    yellow_light = (np.minimum(red, green) >= 175) & (red >= green - 10)
    yellow_light &= (np.minimum(red, green) - blue >= 85) & (green - blue >= 0.65 * (red - blue))
    green_light = (green >= 200) & (green - red >= 75) & (green - blue >= 35)
    visible = [(name, mask) for name, mask in (("red", red_light), ("yellow", yellow_light), ("green", green_light))
               if mask.any()]
    if len(visible) != 1:
        return "unknown"
    color, mask = visible[0]
    if not mask[0].any() or np.count_nonzero(mask) > 0.25 * mask.size:
        return "unknown"
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return color if any(stats[index, cv2.CC_STAT_AREA] >= 3 for index in np.unique(labels[0]) if index) else "unknown"


def classify_signal_color(image_bgr, xyxy, *, content_bounds=None):
    if not all(math.isfinite(coordinate) for coordinate in xyxy):
        return "unknown"
    image_height, image_width = image_bgr.shape[:2]
    left, top, right, bottom = content_bounds or (0, 0, image_width, image_height)
    x1, y1, x2, y2 = np.clip(np.ceil(xyxy), (left, top, left, top), (right, bottom, right, bottom)).astype(int)
    crop = image_bgr[y1:y2, x1:x2]
    height, width = crop.shape[:2]
    short_side = min(height, width)
    if short_side < 2 or max(height, width) < 4:
        return "unknown"

    state = read_lit_regions(crop)
    if state is None:
        state = read_dim_lamp(crop)
    if state in ("unknown", "yellow"):
        state = read_warm_chamber(crop, state)
    if state == "unknown" and has_red_halo(crop):
        state = "red"
    if state == "unknown":
        state = local_emitter_state(crop)
    if state == "unknown" and y1 == top and y2 < bottom and (x1 > left or x2 < right):
        state = clipped_lamp_color(crop)
    if state == "green" and classify_bright_lamps(crop, (0, 0, width, height)) in ("red", "yellow"):
        return "unknown"
    if state != "unknown" and has_opposing_lights(crop):
        return "unknown"
    return state
