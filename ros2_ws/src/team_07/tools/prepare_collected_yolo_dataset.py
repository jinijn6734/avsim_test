import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from augment_school_zone_dataset import ROOT, read_rows, write_rows, yolo_labels
from event_detection_settings import EVENT_5CLASS_CLASSES
from team_07.image_preprocessing import letterbox_bgr, read_bgr


BANK = ROOT / "datasets/prepared/avsim_autonomous_review_20261201"
BASE = ROOT / "datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15"
OUTPUT = ROOT / "datasets/preprocessed/event_detection_5class_autonomous_review_20261201"


def boxes_from_review(row):
    boxes = [tuple(map(int, item.split())) for item in row["boxes"].split(";") if item]
    yolo_labels(boxes, 640, 480)
    if any(min(b[3] - b[1], b[4] - b[2]) < 3 or max(b[3] - b[1], b[4] - b[2]) < 6 for b in boxes):
        raise ValueError(f"이번 보정의 최소 가시 크기보다 작습니다: {row['sample']}")
    if len(set(boxes)) != len(boxes):
        raise ValueError(f"동일 상자 중복: {row['sample']}")
    return boxes


def write_config(path, train="train.txt"):
    names = "".join(f"  {index}: {name}\n" for index, name in enumerate(EVENT_5CLASS_CLASSES))
    base = Path(os.path.relpath(BASE, OUTPUT)).as_posix()
    path.write_text(f"train: {train}\nval: {base}/images/val\ntest: {base}/images/test\nnames:\n" + names, encoding="utf-8")


def write_train_inputs(directory, manifest):
    train_rows = [row for row in manifest if row["split"] == "train"]
    indexed = {Path(row["image"]).name: row for row in train_rows}
    if len(indexed) != len(train_rows):
        raise ValueError("같은 파일 이름의 학습 이미지가 있습니다")
    previous = (BASE / "train_bbox_balanced_622.txt").read_text(encoding="utf-8").splitlines()
    balanced_rows = [indexed[Path(line).name] for line in previous if line.strip()]
    balanced_rows += [row for row in train_rows if row["origin"] == "codex_visual_correction"]
    for name, rows in (("train.txt", train_rows), ("train_balanced_plus_reviewed.txt", balanced_rows)):
        (directory / name).write_text("".join(f"./{row['image']}\n" for row in rows), encoding="utf-8")
    write_config(directory / "data.yaml")
    write_config(directory / "data_balanced_plus_reviewed.yaml", "train_balanced_plus_reviewed.txt")


def build():
    if OUTPUT.exists():
        raise FileExistsError(f"기존 보정 버전을 덮어쓰지 않습니다: {OUTPUT}")
    reviews = read_rows(BANK / "reviews.csv")
    keys = [(row["run"], row["sample"]) for row in reviews]
    if len(keys) != len(set(keys)):
        raise ValueError("중복 프레임 보정입니다")
    accepted = [row for row in reviews if row["status"] == "visual_corrected"]
    if not accepted or any(row["split"] != "train" for row in accepted):
        raise ValueError("새 주행은 보정한 학습 프레임만 편입합니다")
    base_rows = read_rows(BASE / "manifest.csv")
    prior_groups = {row["group"] for row in base_rows}
    for row in accepted:
        if f"avsim_autonomous/{row['run']}" in prior_groups:
            raise ValueError("기존 분할에 같은 수집 주행이 있습니다")
    native = BANK / "labels_native"
    native.mkdir(exist_ok=True)
    for row in accepted:
        content = yolo_labels(boxes_from_review(row), 640, 480)
        (native / f"{int(row['sample']):06}.txt").write_text(content, encoding="utf-8")
    review_by_key = {(row["run"], row["sample"]): row for row in reviews}
    frame_status = []
    for run in sorted({row["run"] for row in reviews}):
        folder = ROOT / "datasets/autonomous_yolo" / run
        for frame in read_rows(folder / "frames.csv"):
            review = review_by_key.get((run, frame["sample"]))
            status = review["status"] if review else "not_selected"
            if not frame["raw_image"]:
                status = "no_saved_image"
            frame_status.append(dict(run=run, sample=frame["sample"],
                                     original=str((folder / frame["raw_image"]).relative_to(ROOT)) if frame["raw_image"] else "",
                                     status=status, split="train" if status == "visual_corrected" else "",
                                     native_label=f"labels_native/{int(frame['sample']):06}.txt" if status == "visual_corrected" else ""))
    write_rows(BANK / "frame_status.csv", frame_status)
    increments = Counter()
    base_relative = Path(os.path.relpath(BASE, OUTPUT))
    manifest = [dict(row, image=(base_relative / row["image"]).as_posix(),
                     label=(base_relative / row["label"]).as_posix()) for row in base_rows]
    additions = []
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{OUTPUT.name}.", dir=OUTPUT.parent) as temporary:
        stage = Path(temporary) / "release"
        (stage / "images/train").mkdir(parents=True)
        (stage / "labels/train").mkdir(parents=True)
        for row in accepted:
            original = ROOT / row["original"]
            image = read_bgr(original)
            if image.shape != (480, 640, 3):
                raise ValueError(f"원본 해상도가 다릅니다: {original}")
            boxes = boxes_from_review(row)
            prepared, geometry = letterbox_bgr(image)
            label = geometry.transform_labels(yolo_labels(boxes, 640, 480), "detect")
            stem = f"avsim_auto_{row['run']}_{int(row['sample']):06}"
            relative_image = f"images/train/{stem}.png"
            relative_label = f"labels/train/{stem}.txt"
            if not cv2.imwrite(str(stage / relative_image), prepared):
                raise OSError(f"전처리 이미지를 저장할 수 없습니다: {stem}")
            (stage / relative_label).write_text(label, encoding="utf-8")
            record = dict.fromkeys(base_rows[0], "")
            signs = sum(box[0] == 4 for box in boxes)
            record.update(stem=stem, split="train", source="avsim_camera", origin="codex_visual_correction",
                          group=f"avsim_autonomous/{row['run']}", image=relative_image, label=relative_label,
                          source_image=row["original"], source_label=str((native / f"{int(row['sample']):06}.txt").relative_to(ROOT)),
                          annotation_scope="Codex_visual_review:person,car,traffic_cone,traffic_light,school_zone_sign",
                          manual_boxes_reference=str((BANK / "reviews.csv").relative_to(ROOT)),
                          label_boxes=str(len(boxes)), removed_crosswalk_boxes="0",
                          school_zone_start_boxes=str(signs if int(row["sample"]) <= 332 else 0),
                          school_zone_end_boxes=str(signs if int(row["sample"]) >= 374 else 0))
            manifest.append(record)
            additions.append(record)
            increments["images"] += 1
            increments["boxes"] += len(boxes)
            increments["negative_images"] += not boxes
            for cls in range(len(EVENT_5CLASS_CLASSES)):
                count = sum(box[0] == cls for box in boxes)
                increments["class_boxes", cls] += count
                increments["class_images", cls] += count > 0
        write_train_inputs(stage, manifest)
        write_rows(stage / "manifest.csv", manifest)
        write_rows(stage / "additions.csv", additions)
        stats = read_rows(BASE / "class_stats.csv")
        for row in stats:
            cls = int(row["class_id"])
            if row["split"] in ("all", "train"):
                for field in ("total_images", "total_boxes", "class_boxes", "class_images"):
                    key = {"total_images": "images", "total_boxes": "boxes"}.get(field, (field, cls))
                    row[field] = str(int(row[field]) + increments[key])
                row["box_share"] = f"{int(row['class_boxes']) / int(row['total_boxes']):.8f}"
                row["image_prevalence"] = f"{int(row['class_images']) / int(row['total_images']):.8f}"
        write_rows(stage / "class_stats.csv", stats)
        stage.rename(OUTPUT)
    print(f"보정 편입: {increments['images']}장, {increments['boxes']}상자, 음성 {increments['negative_images']}장", flush=True)
    print(OUTPUT / "data.yaml", flush=True)


if __name__ == "__main__":
    build()
