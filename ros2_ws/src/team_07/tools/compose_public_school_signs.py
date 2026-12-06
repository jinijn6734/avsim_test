import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from augment_school_zone_dataset import ROOT, letterbox_bgr, read_bgr, read_rows


BASE = ROOT / "datasets/preprocessed/event_detection_5class_avsim_lighting_80_5_15"
BANK = ROOT / "datasets/prepared/public_school_zone_v1"
VIEWS = ((1.0, 0.0, 0.0), (0.93, -0.18, 0.10), (0.86, 0.16, -0.12),
         (0.80, -0.12, -0.12), (0.73, 0.12, 0.16))


def quad(row):
    return np.asarray(row["quad"].split(), dtype=np.float32).reshape(4, 2)


def mask_for(points):
    mask = np.zeros((640, 640), np.uint8)
    return cv2.fillConvexPoly(mask, np.rint(points * 16).astype(np.int32), 255, cv2.LINE_AA, shift=4)


def crop_axis(start, length, points, fraction, offset):
    span = max(round(length * fraction), math.ceil(points.max() - points.min()) + 6)
    span = min(span, length)
    low = max(start, math.ceil(points.max()) + 3 - span)
    high = min(start + length - span, math.floor(points.min()) - 2)
    if low > high:
        raise ValueError("표지 전체를 담을 수 없는 배경 자르기")
    relative = (points.mean() - start) / length + offset
    first = int(np.clip(start + round((length - span) * relative), low, high))
    return first, first + span


def visible_boxes(source, view, geo):
    x, y, right, bottom = view
    sx, sy = geo.resized_width / geo.width, geo.resized_height / geo.height
    result = []
    for part in filter(None, source.split(";")):
        cls, l, t, r, b = map(int, part.split())
        if not (0 <= cls < 4 and 0 <= l < r <= 640 and 0 <= t < b <= 640):
            raise ValueError(f"공개 배경 상자 오류 {part}")
        l, t, r, b = max(l, x), max(t, y), min(r, right), min(b, bottom)
        if l < r and t < b:
            result.append((cls, geo.left + math.floor((l-x)*sx), geo.top + math.floor((t-y)*sy),
                           geo.left + math.ceil((r-x)*sx), geo.top + math.ceil((b-y)*sy)))
    return result


def load_backgrounds(bank):
    records = {r["id"]: r for path in (bank/"backgrounds").glob("*/manifest.csv") for r in read_rows(path)}
    selected = []
    for place in read_rows(bank/"placements.csv"):
        info = records[place["id"]]
        image = read_bgr(ROOT/info["image"])
        l, t, r, b = map(int, info["crop"].split())
        original = read_bgr(ROOT/info["original"])
        base, geo = letterbox_bgr(original[t:b, l:r])
        if not np.array_equal(image, base):
            raise ValueError(f"배경과 원본 자르기가 다릅니다 {info['id']}")
        old, target = quad(info), quad(place)
        if any(cv2.pointPolygonTest(target, tuple(map(float, vertex)), True) < 0 for vertex in old):
            raise ValueError(f"교체할 원판이 남습니다 {info['id']}")
        alpha = mask_for(target)
        for box in filter(None, info["boxes_640"].split(";")):
            cls, x1, y1, x2, y2 = map(int, box.split())
            if np.any(alpha[y1:y2, x1:x2] >= 128):
                raise ValueError(f"기존 객체를 덮는 판재 위치 {info['id']} {cls}")
        luminance = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        light = np.percentile(luminance[mask_for(old) >= 128], 85)
        selected.append((info, image, geo, target, alpha, light))
    return selected


def load_donors(bank, base):
    manifest = {r["stem"]:r for r in read_rows(base/"manifest.csv")}
    donors = {"start": [], "end": []}
    for data in read_rows(bank/"donors.csv"):
        row = manifest[data["stem"]]
        if (row["split"] != "train" or row["origin"] != "manual_photo"
                or row["group"] != "avsim_school_seed_" + data["seed"]):
            raise ValueError(f"학습용 주행 판재가 아닙니다 {data['stem']}")
        pic = read_bgr(base/row["image"])
        face = quad(data)
        luminance = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY)
        light = np.percentile(luminance[mask_for(face) >= 128], 85)
        donors[data["phase"]].append((data, pic, face, light))
    return donors


def make_composite(background, donor, view_number):
    info, image, base_geo, target, alpha, base_light = background
    _, source, face, face_light = donor
    gain = float(np.clip(base_light / max(1, face_light), 0.82, 1.85))
    lut = np.rint(np.clip(np.arange(256) * gain, 0, 255)).astype(np.uint8)
    projection = cv2.getPerspectiveTransform(face, target)
    warped = cv2.warpPerspective(cv2.LUT(source, lut), projection, (640, 640), flags=cv2.INTER_LINEAR)
    opacity = alpha.astype(np.float32)[:, :, None] / 255
    composite = np.rint(image*(1-opacity) + warped*opacity).astype(np.uint8)
    frac, dx, dy = VIEWS[view_number]
    left, right = crop_axis(base_geo.left, base_geo.resized_width, target[:, 0], frac, dx)
    top, bottom = crop_axis(base_geo.top, base_geo.resized_height, target[:, 1], frac, dy)
    view = left, top, right, bottom
    canvas, geo = letterbox_bgr(composite[top:bottom, left:right])
    visible = cv2.resize(alpha[top:bottom, left:right], (geo.resized_width, geo.resized_height),
                         interpolation=cv2.INTER_LINEAR)
    x, y, w, h = cv2.boundingRect(np.uint8(visible >= 128))
    x += geo.left
    y += geo.top
    boxes = visible_boxes(info["boxes_640"], view, geo) + [(4, x, y, x+w, y+h)]
    corners = (target - [left, top]) * [geo.resized_width/geo.width, geo.resized_height/geo.height]
    corners += [geo.left, geo.top]
    return canvas, boxes, view, corners, gain


def compose(bank=BANK, base=BASE):
    destination = bank/"composites"
    if destination.exists():
        raise FileExistsError(destination)
    backgrounds = load_backgrounds(bank)
    donors = load_donors(bank, base)
    rows = []
    with TemporaryDirectory(prefix=".public_school_", dir=bank) as work:
        stage = Path(work)/"composites"
        (stage/"images").mkdir(parents=True)
        for phase_id, phase in enumerate(("start", "end")):
            for i in range(40):
                group_index = i % len(backgrounds)
                cycle = i // len(backgrounds)
                background = backgrounds[group_index]
                donor = donors[phase][(group_index + cycle) % len(donors[phase])]
                view_number = (group_index + cycle + 2*phase_id) % len(VIEWS)
                canvas, boxes, view, corners, gain = make_composite(background, donor, view_number)
                bg = background[0]
                face = donor[0]
                stem = f"pubsz_{bg['id']}_{phase}_{cycle+1:02d}"
                local = Path("images")/(stem + ".png")
                if not cv2.imwrite(str(stage/local), canvas) or not np.array_equal(read_bgr(stage/local), canvas):
                    raise OSError(f"합성 PNG 저장 오류 {stem}")
                rows.append(dict(stem=stem, group=bg["group"], image=(destination/local).relative_to(ROOT).as_posix(),
                                 boxes_640=";".join(" ".join(map(str, box)) for box in boxes),
                                 start=int(phase=="start"), end=int(phase=="end"), background_id=bg["id"],
                                 original=bg["original"], source_url=bg["source_url"], author=bg["author"],
                                 license=bg["license"], license_url=bg["license_url"],
                                 donor_stem=face["stem"], donor_seed=face["seed"], view=" ".join(map(str, view)),
                                 quad=" ".join(f"{v:.2f}" for v in corners.flatten()), face_gain=f"{gain:.4f}"))
        with (stage/"manifest.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        stage.rename(destination)
    print(f"공개 어린이보호구역 배경 {len(backgrounds)}개, train 합성 {len(rows)}장")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    compose()
