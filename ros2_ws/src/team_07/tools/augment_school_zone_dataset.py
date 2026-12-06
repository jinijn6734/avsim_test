import argparse
import csv
import os
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from event_detection_settings import EVENT_5CLASS_CLASSES, EVENT_5CLASS_DATA_FOLDER

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE))
from team_07.image_preprocessing import letterbox_bgr, read_bgr

BANK = ROOT / "datasets/prepared/avsim_school_zone_sign_v1"
VERSION = "event_detection_5class_avsim_school_zone_sign_80_5_15"
SPLITS = ("train", "val", "test")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def yolo_labels(boxes, w, h):
    labels = []
    for cls, x1, y1, x2, y2 in boxes:
        if not (0 <= cls < len(EVENT_5CLASS_CLASSES) and 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"라벨 좌표 오류 {cls, x1, y1, x2, y2} ({w}, {h})")
        labels.append(f"{cls:d} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}\n")
    return "".join(labels)


def prepare_photo(record):
    if record.get("prepared_image"):
        frame = read_bgr(ROOT / record["prepared_image"])
        if frame.shape != (640, 640, 3) or record["source"] != "avsim_camera":
            raise ValueError(f"검수한 640×640 카메라 PNG가 필요합니다 {record['stem']}")
        boxes = [tuple(map(int, entry.split())) for entry in record["boxes_640"].split(";") if entry]
        if sum(b[0] == 4 for b in boxes) != int(record["start"]) + int(record["end"]):
            raise ValueError(f"보호구역 판독과 상자 수 불일치 {record['stem']}")
        return frame, yolo_labels(boxes, frame.shape[1], frame.shape[0])
    frame = read_bgr(ROOT / record["original"])
    height, width = frame.shape[:2]
    if (width, height) != (640, 480) or record["source"] != "avsim_camera":
        raise ValueError(f"640×480 AVSim 카메라 원본이 필요합니다 {record['stem']}")
    boxes = [tuple(map(int, entry.split())) for entry in record["boxes"].split(";") if entry]
    if sum(box[0] == 4 for box in boxes) != int(record["start"]) + int(record["end"]):
        raise ValueError(f"보호구역 수동 판독과 상자 수 불일치 {record['stem']}")
    prepared, geometry = letterbox_bgr(frame)
    return prepared, geometry.transform_labels(yolo_labels(boxes, width, height), "detect")


def transform_train(frame, label, recipe):
    w, h = 640, 480
    x, y = 0, 80
    content = frame[y:y+h, x:x+w]
    if recipe != "near":
        exponent = {"shade": 1.25, "bright": 0.84, "soft": 1.0}[recipe]
        lut = np.rint(255 * (np.arange(256)/255)**exponent).astype(np.uint8)
        frame = frame.copy()
        frame[y:y+h, x:x+w] = (cv2.GaussianBlur(content, (3, 3), 0.65) if recipe == "soft"
                               else cv2.LUT(content, lut))
        return frame, label

    boxes = []
    for line in label.splitlines():
        cls, cx, cy, bw, bh = map(float, line.split())
        boxes.append((int(cls), (cx-bw/2)*640-x, (cy-bh/2)*640-y, (cx+bw/2)*640-x, (cy+bh/2)*640-y))
    signs = np.asarray([box[1:] for box in boxes if box[0] == 4])
    left, top = signs[:, :2].min(axis=0)
    right, bottom = signs[:, 2:].max(axis=0)
    factor = min(1.0, max(0.80, (right-left+8)/w, (bottom-top+8)/h))
    cw, ch = round(w*factor), round(h*factor)
    x = int(np.clip(round((left+right-cw)/2), 0, w-cw))
    y = int(np.clip(round((top+bottom-ch)/2), 0, h-ch))
    kept = []
    for cls, x1, y1, x2, y2 in boxes:
        a, b = np.clip([x1-x, x2-x], 0, cw)
        c, d = np.clip([y1-y, y2-y], 0, ch)
        if a < b and c < d:
            kept.append((cls, a, c, b, d))
    cropped, geometry = letterbox_bgr(content[y:y+ch, x:x+cw])
    return cropped, geometry.transform_labels(yolo_labels(kept, cw, ch), "detect")


def place_reference(background, reference, record):
    x1, y1, x2, y2, gx, gy = (int(record[k]) for k in ("xmin", "ymin", "xmax", "ymax", "ground_x", "ground_y"))
    width, height = x2-x1, y2-y1
    center = (x1+x2)/2
    half_post = max(0.5, width*0.038)
    post_src = [(424,206), (427,206), (427,281), (425,281)]
    post_dst = [(center-half_post,y2-2), (center+half_post,y2-2), (gx+half_post,gy), (gx-half_post,gy)]
    face_src = [(403,146), (446,144), (446,202), (403,204)]
    face_dst = [(x1,y1+height*0.035), (x2-1,y1), (x2-1,y2-1-height*0.035), (x1,y2-1)]
    for source, target in ((post_src, post_dst), (face_src, face_dst)):
        polygon = np.asarray(target, dtype=np.float32)
        matrix = cv2.getPerspectiveTransform(np.asarray(source, np.float32), polygon)
        warped = cv2.warpPerspective(reference, matrix, (640,480))
        alpha = np.zeros((480,640), np.uint8)
        cv2.fillConvexPoly(alpha, np.rint(polygon*16).astype(np.int32), 255, cv2.LINE_AA, shift=4)
        blend = alpha[...,None].astype(np.float32)/255
        background = np.rint(background*(1-blend) + warped*blend).astype(np.uint8)
    prepared, geometry = letterbox_bgr(background)
    return prepared, geometry.transform_labels(yolo_labels([(4,x1,y1,x2,y2)],640,480), "detect")


def build(base, destination, mode, bank=BANK):
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(base.resolve()):
        raise FileExistsError(destination)
    rows = read_rows(base / "manifest.csv")
    index = {r["stem"]: r for r in rows}
    groups = {r["group"]: r["split"] for r in rows}
    review = {r["stem"]: r["decision"] for r in read_rows(bank / "base_review.csv")}
    prior_signs = {r["stem"] for r in rows if int(r["school_zone_start_boxes"]) or int(r["school_zone_end_boxes"])}
    if set(review) != prior_signs or set(review.values()) != {"keep", "hard_negative"}:
        raise ValueError("이전 보호구역 표지 원본 전량을 검수해야 합니다.")
    sources = read_rows(bank / "photos.csv")
    seed_splits = {r["seed"]: r["split"] for r in read_rows(bank / "capture_split.csv")}
    for photo in sources:
        if seed_splits[photo["seed"]] != photo["split"] or photo["group"] != f"avsim_school_seed_{photo['seed']}":
            raise ValueError(f"사전 지정한 주행 분할과 다른 사진입니다 {photo['stem']}")
    recipes = read_rows(bank / "variants.csv")
    stats = read_rows(base / "class_stats.csv")
    increments = {s: Counter() for s in ("all", *SPLITS)}
    blank = dict.fromkeys(rows[0], "")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as temp:
        stage = Path(temp) / "release"
        for split in SPLITS:
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
        for row in rows:
            for field in ("image", "label"):
                rel = row[field]
                if field == "label" and review.get(row["stem"]) == "hard_negative":
                    lines = (base/rel).read_text().splitlines()
                    kept = [line for line in lines if line.split()[0] != "4"]
                    n = len(lines) - len(kept)
                    if not n:
                        raise ValueError(f"검수한 보호구역 라벨이 없습니다 {rel}")
                    (stage/rel).write_text("".join(line + "\n" for line in kept))
                    row.update(origin="avsim_sign_review", label_boxes=str(len(kept)), school_zone_start_boxes="0",
                               school_zone_end_boxes="0", manual_boxes_reference="base_review.csv")
                    for scope in ("all", row["split"]):
                        increments[scope]["boxes"] -= n
                        increments[scope]["class_boxes", 4] -= n
                        increments[scope]["class_images", 4] -= 1
                    continue
                if mode == "hardlink":
                    source_file = base / rel
                    os.link(source_file.resolve() if source_file.is_symlink() else source_file, stage / rel)
                else:
                    (stage/rel).symlink_to(os.path.relpath(base/rel, start=(destination/rel).parent))

        def add(row, image, label, prepared_path=None):
            split, stem = row["split"], row["stem"]
            if stem in index or split not in SPLITS or groups.setdefault(row["group"], split) != split:
                raise ValueError(f"이미지 중복 또는 그룹 분할 오류 {stem}")
            row["image"], row["label"] = f"images/{split}/{stem}.png", f"labels/{split}/{stem}.txt"
            if image.shape != (640, 640, 3):
                raise ValueError(f"학습 이미지 크기 오류 {stem}")
            if prepared_path:
                shutil.copyfile(prepared_path, stage / row["image"])
            elif not cv2.imwrite(str(stage / row["image"]), image):
                raise ValueError(f"이미지 저장 실패 {stem}")
            (stage / row["label"]).write_text(label, encoding="utf-8")
            counts = Counter(int(v.split()[0]) for v in label.splitlines())
            row["label_boxes"] = sum(counts.values())
            for scope in (split, "all"):
                c = increments[scope]
                c["images"] += 1
                c["boxes"] += row["label_boxes"]
                for cls, n in counts.items():
                    c["class_boxes", cls] += n
                    c["class_images", cls] += 1
            rows.append(row)
            index[stem] = row

        for s in sources:
            frame, label = prepare_photo(s)
            row = dict(blank, stem=s["stem"], split=s["split"], group=s["group"], source=s["source"],
                       source_image=s["original"], source_reference=s["page"], origin="manual_photo",
                       manual_boxes_reference="photos.csv", annotation_scope="visible five classes in reviewed view",
                       removed_crosswalk_boxes=0, school_zone_start_boxes=s["start"], school_zone_end_boxes=s["end"])
            add(row, frame, label, ROOT / s["prepared_image"] if s.get("prepared_image") else None)
        donor = index["assignment_school_zone"]
        reference = read_bgr(ROOT / donor["source_image"])
        for placement in read_rows(bank / "placements.csv"):
            parent = index[placement["parent"]]
            if parent["split"] != "train" or parent["group"] != donor["group"]:
                raise ValueError(f"합성 배경과 표지 원본은 같은 학습 그룹이어야 합니다 {parent['stem']}")
            background = read_bgr(ROOT / parent["source_image"])
            prepared, sign_label = place_reference(background, reference, placement)
            label = (base/parent["label"]).read_text().rstrip() + "\n" + sign_label
            row = dict(parent, stem=placement["stem"], origin="train_composite",
                       manual_boxes_reference="placements.csv", school_zone_start_boxes=1, school_zone_end_boxes=0)
            add(row, prepared, label.lstrip())
        for s in recipes:
            parent = index[s["parent"]]
            original_root = stage if parent["origin"] == "manual_photo" else base
            if parent["split"] != "train" or parent["origin"] in ("train_variant", "train_composite"):
                raise ValueError(f"증강은 train 원본만 허용합니다 {s}")
            im = read_bgr(original_root / parent["image"])
            txt = (original_root / parent["label"]).read_text()
            if not any(t.split()[0] == "4" for t in txt.splitlines()):
                raise ValueError(f"보호구역 표지 원본이 아닙니다 {s}")
            changed, label = transform_train(im, txt, s["transform"])
            row = dict(parent, stem=s["stem"], origin="train_variant", manual_boxes_reference="variants.csv",
                       removed_crosswalk_boxes=0)
            add(row, changed, label)
        totals = Counter(r["split"] for r in rows)
        if any(totals[s]*100 != len(rows)*pct for s,pct in zip(SPLITS,(80,5,15))):
            raise ValueError(f"80/5/15 분할 오류 {totals}")
        for row in stats:
            c = increments[row["split"]]
            cls = int(row["class_id"])
            for field,key in (("total_images","images"),("total_boxes","boxes"),("class_boxes",("class_boxes",cls)),
                              ("class_images",("class_images",cls))):
                row[field] = int(row[field]) + c[key]
            row["box_share"] = f"{row['class_boxes']/row['total_boxes']:.8f}"
            row["image_prevalence"] = f"{row['class_images']/row['total_images']:.8f}"
        write_rows(stage / "manifest.csv", rows)
        write_rows(stage / "class_stats.csv", stats)
        shutil.copyfile(base / "data.yaml", stage / "data.yaml")
        for name in ("photos.csv", "base_review.csv", "variants.csv", "placements.csv", "capture_split.csv",
                     "observed_signs.jpg", "reference_variants.jpg", "composite_review.jpg", "README.egm.md"):
            shutil.copyfile(bank / name, stage / name)
        if (bank / "lighting_frames.csv").is_file():
            for name in ("manual_review_640.csv", "seed_splits.csv", "lighting_frames.csv", "lighting_by_class.csv",
                         "capture_summary.csv", "review_queue.csv", "lighting_examples.jpg"):
                shutil.copyfile(bank / name, stage / name)
        stage.rename(destination)
    print(destination, dict(totals), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="검수한 보호구역 표지와 학습용 변형을 새 버전으로 추가한다.")
    parser.add_argument("--base", type=Path, default=ROOT / EVENT_5CLASS_DATA_FOLDER)
    parser.add_argument("--bank", type=Path, default=BANK)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("symlink", "hardlink"), default="symlink")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    build(args.base.resolve(), args.output or args.base.resolve().with_name(VERSION), args.mode, args.bank)
