import argparse
import math
import os
import shutil
from collections import Counter, defaultdict
from filecmp import cmp
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from augment_school_zone_dataset import ROOT, SPLITS, read_rows, write_rows, yolo_labels
from event_detection_settings import EVENT_5CLASS_CLASSES
from team_07.image_preprocessing import IMAGE_SIZE, letterbox_bgr, read_bgr

DATASETS = ROOT / "datasets/preprocessed"
BASE = DATASETS / "event_detection_5class_avsim_lighting_80_5_15"
PREVIOUS = DATASETS / "event_detection_5class_avsim_school_zone_sign_v2_80_5_15"
PRIMARY = DATASETS / "avsim_low_speed_lighting_v1_640"
RELEASE = DATASETS / "event_detection_5class_public_school_zone_80_5_15"
BANK = ROOT / "datasets/prepared/public_school_zone_v1"
BASE_COUNTS = Counter(train=19072, val=1192, test=3576)
PREVIOUS_COUNTS = Counter(train=14256, val=891, test=2673)
PRIMARY_COUNTS = Counter(train=4233, val=301, test=473)
ADDITIONAL_COUNTS = Counter(train=80, val=5, test=15)
FINAL_COUNTS = Counter(train=16800, val=1050, test=3150)
TEST_EXCLUSIONS = {("691503446", "000472_0319.50m.png"), ("691503446", "000473_0320.50m.png")}


def ensure_new(destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)


def base_manifest(base):
    rows = read_rows(base / "manifest.csv")
    if Counter(row["split"] for row in rows) != BASE_COUNTS or len({row["stem"] for row in rows}) != len(rows):
        raise ValueError(f"보관용 v3의 분할 또는 이미지 이름 오류 {base}")
    return rows


def project_path(value):
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts or not relative.name:
        raise ValueError(f"프로젝트 루트 상대 경로가 필요합니다 {value}")
    return ROOT / relative


def label_counts(path):
    counts = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        tokens = line.split()
        if len(tokens) != 5:
            raise ValueError(f"검출 라벨의 항목 수 오류 {path}")
        cls = int(tokens[0])
        cx, cy, width, height = map(float, tokens[1:])
        if (cls not in range(len(EVENT_5CLASS_CLASSES))
                or not all(math.isfinite(v) for v in (cx, cy, width, height))
                or min(width, height) <= 0
                or min(cx - width / 2, cy - height / 2) < -1e-7
                or max(cx + width / 2, cy + height / 2) > 1 + 1e-7):
            raise ValueError(f"검출 클래스 또는 상자 좌표 오류 {path}")
        counts[cls] += 1
    return counts


def primary_frames(base, archive, previous):
    frames = read_rows(PRIMARY / "frames.csv")
    status = {(r["seed"], r["file"]): r for r in read_rows(PRIMARY / "label_status.csv")}
    lighting = {r["original"]: r for r in read_rows(base / "lighting_frames.csv")}
    queue = {r["original"]: r for r in read_rows(base / "review_queue.csv")}
    by_original = {r["source_image"]: r for r in archive}
    old_stems = {r["stem"] for r in previous}
    if Counter(r["split"] for r in frames) != PRIMARY_COUNTS or len(status) != len(frames):
        raise ValueError("전처리 원본 5,007장과 수동 검수 상태가 필요합니다.")
    records = []
    for frame in frames:
        checked = status[frame["seed"], frame["file"]]
        row = by_original[frame["original"]]
        if (checked["canvas_status"] not in ("verified_positive", "verified_empty")
                or checked["split"] != frame["split"] or row["split"] != frame["split"]):
            raise ValueError(f"수동 검수 또는 시드 분할 오류 {frame['original']}")
        image = PRIMARY / frame["image"]
        label = PRIMARY / checked["label"]
        if not image.is_file():
            raise FileNotFoundError(image)
        counts = label_counts(label)
        if counts[4] != int(row["school_zone_start_boxes"]) + int(row["school_zone_end_boxes"]):
            raise ValueError(f"640 수동 라벨과 표지 역할 불일치 {row['stem']}")
        condition = "|".join(sorted(lighting[frame["original"]]["lighting"].split("|")))
        distance = float(Path(frame["file"]).stem.rsplit("_", 1)[1][:-1])
        records.append(dict(frame, stem=row["stem"], counts=counts, prepared_image=image,
                            prepared_label=label, revised=row["stem"] in old_stems,
                            lighting=condition, phase_hint=queue[frame["original"]]["phase_hint"],
                            location_bin_m=int(distance // 100) * 100))
    if Counter(r["split"] for r in records if r["revised"]) != Counter(test=9):
        raise ValueError("기존 test 9장만 원본 5,007장과 겹쳐야 합니다.")
    return records


def choose_diverse(records, count):
    strata = defaultdict(list)
    for record in records:
        key = (record["seed"], record["lighting"], record["phase_hint"],
               tuple(sorted(record["counts"])), record["location_bin_m"])
        strata[key].append(record)
    if not len(strata) <= count <= len(records):
        raise ValueError("모든 조명·대상·구간 묶음을 보존할 수 없는 선택 수입니다.")
    keys = sorted(strata)
    capacity = len(records) - len(keys)
    remaining = count - len(keys)
    quotas = {key: 1 for key in keys}
    fractions = {}
    if capacity:
        for key in keys:
            extra, fractions[key] = divmod(remaining * (len(strata[key]) - 1), capacity)
            quotas[key] += extra
        for key in sorted(keys, key=lambda k: (-fractions[k], k))[:count - sum(quotas.values())]:
            quotas[key] += 1
    selected = set()
    for key in keys:
        frames = sorted(strata[key], key=lambda r: r["file"])
        n = quotas[key]
        offsets = [len(frames) // 2] if n == 1 else [round(i * (len(frames) - 1) / (n - 1)) for i in range(n)]
        selected.update(frames[i]["stem"] for i in offsets)
    if len(selected) != count:
        raise ValueError("다양성 선택 수가 목표와 다릅니다.")
    return selected


def select_primary(records, bank):
    donors = {row["donor_stem"] for row in read_rows(bank / "composites/manifest.csv")}
    available = Counter(r["split"] for r in records if not r["revised"])
    units = min(available[s] // factor for s, factor in zip(SPLITS, (16, 1, 3)))
    targets = Counter({s: units * factor for s, factor in zip(SPLITS, (16, 1, 3))})
    if targets != Counter(train=2464, val=154, test=462):
        raise ValueError(f"최대 균형 부분집합의 수가 예상과 다릅니다 {targets}")
    mandatory = {r["stem"] for r in records if r["split"] == "train" and (r["counts"][4] or r["stem"] in donors)}
    selected = {r["stem"] for r in records if r["revised"]} | mandatory
    for split in ("train", "val"):
        candidates = [r for r in records if r["split"] == split and r["stem"] not in selected]
        selected |= choose_diverse(candidates, targets[split] - sum(r["split"] == split and r["stem"] in selected for r in records))
    for record in records:
        if record["split"] == "test" and not record["revised"]:
            if (record["seed"], record["file"]) in TEST_EXCLUSIONS:
                if record["counts"]:
                    raise ValueError("시험 제외 두 장은 비표지·비객체 도로 장면이어야 합니다.")
            else:
                selected.add(record["stem"])
    if Counter(r["split"] for r in records if r["stem"] in selected and not r["revised"]) != targets:
        raise ValueError("원본 추가 부분집합이 80/5/15와 다릅니다.")
    trace = []
    for record in records:
        kept = record["stem"] in selected
        if record["revised"]:
            decision, reason = "selected_revised", "existing_v2_test_label_update"
        elif not kept:
            decision = "not_selected"
            reason = "non_object_adjacent_test_road" if record["split"] == "test" else "balanced_subset_capacity"
        else:
            decision = "selected_new"
            reasons = []
            if record["split"] == "train" and record["counts"][4]:
                reasons.append("all_train_school_zone_signs")
            if record["stem"] in donors:
                reasons.append("composite_donor")
            reason = ";".join(reasons) if reasons else "test_preserved" if record["split"] == "test" else "stratified_temporal_coverage"
        trace.append(dict(seed=record["seed"], file=record["file"], split=record["split"], stem=record["stem"],
                          original=record["original"], prepared_image=record["prepared_image"].relative_to(ROOT).as_posix(),
                          prepared_label=record["prepared_label"].relative_to(ROOT).as_posix(), decision=decision,
                          reason=reason, lighting=record["lighting"], phase_hint=record["phase_hint"],
                          location_bin_m=record["location_bin_m"], class_ids=";".join(map(str, sorted(record["counts"]))),
                          label_boxes=sum(record["counts"].values()), school_zone_sign_boxes=record["counts"][4]))
    return selected, trace


def selected_manifest(base, bank, archive):
    previous = read_rows(PREVIOUS / "manifest.csv")
    if Counter(row["split"] for row in previous) != PREVIOUS_COUNTS:
        raise ValueError("기존 v2 17,820장의 분할 오류입니다.")
    records = primary_frames(base, archive, previous)
    selected, trace = select_primary(records, bank)
    revised = {r["stem"] for r in records if r["revised"]}
    index = {r["stem"]: r for r in archive}
    rows = []
    for row in previous:
        current = index[row["stem"]]
        if row["stem"] not in revised and current != row:
            raise ValueError(f"보존할 기존 v2 행이 바뀌었습니다 {row['stem']}")
        rows.append(dict(current))
    rows.extend(dict(index[r["stem"]]) for r in records if not r["revised"] and r["stem"] in selected)
    sources = {r["stem"]: {"image": r["prepared_image"], "label": r["prepared_label"]}
               for r in records if r["stem"] in selected}
    for row in rows:
        if row["stem"] in sources and (base / row["label"]).read_bytes() != sources[row["stem"]]["label"].read_bytes():
            raise ValueError(f"v3와 전처리 원본의 수동 라벨이 다릅니다 {row['stem']}")
    return rows, sources, trace


def prepare_additions(base, rows, bank, archive):
    composites = read_rows(bank / "composites/manifest.csv")
    holdouts = read_rows(bank / "holdout/manifest.csv")
    if len(composites) != ADDITIONAL_COUNTS["train"] or Counter(row["split"] for row in holdouts) != {
        split: ADDITIONAL_COUNTS[split] for split in ("val", "test")
    }:
        raise ValueError("합성 train 80장과 실제 val 5장·test 15장이 필요합니다.")
    index = {row["stem"]: row for row in rows}
    groups = {row["group"]: row["split"] for row in archive}
    origins = {row["source_image"]: row["split"] for row in archive}
    seed_splits = {row["seed"]: row["split"] for row in read_rows(base / "capture_split.csv")}
    stems = set(index)
    blank = dict.fromkeys(rows[0], "")
    additions = []
    for samples, composite in ((composites, True), (holdouts, False)):
        for sample in samples:
            image = project_path(sample["image"])
            original = project_path(sample["original"])
            if composite:
                split = sample.get("split") or "train"
                stem = sample["stem"]
                donor = index.get(sample["donor_stem"])
                donor_seed = sample["donor_seed"]
                if (split != "train" or donor is None or donor["split"] != "train"
                        or donor["source"] != "avsim_camera" or donor["origin"] != "manual_photo"
                        or seed_splits.get(donor_seed) != "train"
                        or f"seed_{donor_seed}" not in Path(donor["source_image"]).parts):
                    raise ValueError(f"합성에 쓸 판재는 train의 실제 촬영본이어야 합니다 {stem}")
                if not all(sample[field] for field in ("source_url", "author", "license", "license_url")):
                    raise ValueError(f"공개 배경 출처 또는 이용 조건이 없습니다 {stem}")
                source, origin, reference = "public_school_background", "train_composite", sample["source_url"]
                review = "public_school_composites.csv"
            else:
                split, seed = sample["split"], sample["seed"]
                stem = image.stem
                if (seed_splits.get(seed) != split or sample["group"] != f"avsim_school_seed_{seed}"
                        or groups.get(sample["group"]) != split or f"seed_{seed}" not in original.parts
                        or sample["original"] in origins):
                    raise ValueError(f"검증·시험은 기존 분할의 미사용 실제 프레임이어야 합니다 {stem}")
                source, origin = "avsim_camera", "manual_photo"
                reference = original.with_name("scenario_result.json").relative_to(ROOT).as_posix()
                review = "public_school_holdouts.csv"
            if (not stem or Path(stem).name != stem or stem in stems or not sample["group"]
                    or groups.setdefault(sample["group"], split) != split
                    or origins.setdefault(sample["original"], split) != split):
                raise ValueError(f"중복 이미지 이름 또는 분할 혼합 {stem}")
            stems.add(stem)
            if image.suffix.lower() != ".png" or not original.is_file():
                raise ValueError(f"전처리 PNG 또는 원본 경로 오류 {stem}")
            pixels = read_bgr(image)
            if pixels.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
                raise ValueError(f"640×640 전처리 PNG가 필요합니다 {stem}")
            if not composite:
                camera = read_bgr(original)
                if camera.shape != (480, 640, 3) or not np.array_equal(pixels, letterbox_bgr(camera)[0]):
                    raise ValueError(f"실제 카메라 원본과 전처리 PNG가 다릅니다 {stem}")
            boxes = [tuple(map(int, box.split())) for box in sample["boxes_640"].split(";") if box]
            label = yolo_labels(boxes, IMAGE_SIZE, IMAGE_SIZE)
            counts = Counter(box[0] for box in boxes)
            start, end = int(sample["start"]), int(sample["end"])
            if min(start, end) < 0 or start + end != 1 or counts[4] != 1:
                raise ValueError(f"시작·해제와 클래스 4 상자가 일치해야 합니다 {stem}")
            if composite and (start > int(donor["school_zone_start_boxes"]) or end > int(donor["school_zone_end_boxes"])):
                raise ValueError(f"합성 표지 역할이 촬영 원본의 주석과 다릅니다 {stem}")
            row = dict(blank, stem=stem, split=split, source=source, origin=origin, group=sample["group"],
                       image=f"images/{split}/{stem}.png", label=f"labels/{split}/{stem}.txt",
                       source_image=sample["original"], source_reference=reference,
                       annotation_scope="visible five classes in reviewed 640 image",
                       manual_boxes_reference=review, label_boxes=sum(counts.values()),
                       removed_crosswalk_boxes=0, school_zone_start_boxes=start, school_zone_end_boxes=end)
            additions.append((row, image, label))
    return additions


def actual_stats(stage, rows):
    totals, boxes, images = Counter(), Counter(), Counter()
    by_stem = {}
    for row in rows:
        counts = label_counts(stage / row["label"])
        if sum(counts.values()) != int(row["label_boxes"]):
            raise ValueError(f"매니페스트와 실제 라벨 상자 수 불일치 {row['stem']}")
        by_stem[row["stem"]] = counts
        for scope in ("all", row["split"]):
            totals[scope, "images"] += 1
            totals[scope, "boxes"] += sum(counts.values())
            for cls, count in counts.items():
                boxes[scope, cls] += count
                images[scope, cls] += 1
    stats = []
    for scope in ("all", *SPLITS):
        for cls, name in enumerate(EVENT_5CLASS_CLASSES):
            stats.append(dict(split=scope, class_id=cls, class_name=name, total_images=totals[scope, "images"],
                              total_boxes=totals[scope, "boxes"], class_boxes=boxes[scope, cls],
                              class_images=images[scope, cls], box_share=f"{boxes[scope, cls] / totals[scope, 'boxes']:.8f}",
                              image_prevalence=f"{images[scope, cls] / totals[scope, 'images']:.8f}"))
    return stats, by_stem


def write_metadata(stage, base, bank, rows, trace, by_stem):
    stems = {row["stem"] for row in rows}
    kept = [row for row in trace if row["decision"] != "not_selected"]
    originals = {row["original"] for row in kept}
    keys = {(row["seed"], row["file"]) for row in kept}
    seeds = {row["group"].removeprefix("avsim_school_seed_") for row in rows if row["group"].startswith("avsim_school_seed_")}
    for name in ("data.yaml", "variants.csv", "placements.csv", "base_review.csv"):
        shutil.copyfile(base / name, stage / name)
    for name, field, allowed in (("photos.csv", "stem", stems), ("capture_split.csv", "seed", seeds),
                                 ("seed_splits.csv", "seed", {r["seed"] for r in kept}),
                                 ("lighting_frames.csv", "original", originals), ("review_queue.csv", "original", originals)):
        write_rows(stage / name, [row for row in read_rows(base / name) if row[field] in allowed])
    write_rows(stage / "manual_review_640.csv", [row for row in read_rows(base / "manual_review_640.csv")
                                               if (row["seed"], row["file"]) in keys])
    summary = []
    for seed in sorted({r["seed"] for r in trace}):
        source = [r for r in trace if r["seed"] == seed]
        selected = [r for r in source if r["decision"] != "not_selected"]
        summary.append(dict(seed=seed, split=source[0]["split"], archived_frames=len(source),
                            selected_new=sum(r["decision"] == "selected_new" for r in source),
                            revised_previous=sum(r["decision"] == "selected_revised" for r in source),
                            not_selected=sum(r["decision"] == "not_selected" for r in source),
                            archived_sign_frames=sum(int(r["school_zone_sign_boxes"]) > 0 for r in source),
                            archived_sign_boxes=sum(int(r["school_zone_sign_boxes"]) for r in source),
                            selected_sign_frames=sum(int(r["school_zone_sign_boxes"]) > 0 for r in selected),
                            selected_sign_boxes=sum(int(r["school_zone_sign_boxes"]) for r in selected)))
    write_rows(stage / "selection.csv", trace)
    write_rows(stage / "capture_summary.csv", summary)
    lighting_stats = []
    for split in SPLITS:
        conditions = sorted({c for row in kept if row["split"] == split for c in row["lighting"].split("|")})
        for condition in conditions:
            members = [r for r in kept if r["split"] == split and condition in r["lighting"].split("|")]
            for cls, name in enumerate(EVENT_5CLASS_CLASSES):
                counts = [by_stem[r["stem"]][cls] for r in members]
                lighting_stats.append(dict(split=split, condition=condition, class_id=cls, class_name=name,
                                           condition_frames=len(members), class_frames=sum(c > 0 for c in counts), boxes=sum(counts)))
    write_rows(stage / "lighting_by_class.csv", lighting_stats)
    for source, target in (("composites/manifest.csv", "public_school_composites.csv"),
                           ("holdout/manifest.csv", "public_school_holdouts.csv"),
                           ("donors.csv", "public_school_donors.csv"),
                           ("placements.csv", "public_school_placements.csv"),
                           ("README.egm.md", "README.egm.md")):
        shutil.copyfile(bank / source, stage / target)
    return summary


def create_split_dirs(stage):
    for folder in ("images", "labels"):
        for split in SPLITS:
            (stage / folder / split).mkdir(parents=True)


def build(base=BASE, bank=BANK, destination=RELEASE):
    ensure_new(destination)
    archive = base_manifest(base)
    rows, sources, trace = selected_manifest(base, bank, archive)
    additions = prepare_additions(base, rows, bank, archive)
    updated = [*rows, *(row for row, _, _ in additions)]
    if Counter(row["split"] for row in updated) != FINAL_COUNTS:
        raise ValueError("최종 21,000장이 80/5/15 분할과 일치하지 않습니다.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}.", dir=destination.parent) as temp:
        stage = Path(temp)
        create_split_dirs(stage)
        for row in rows:
            for field in ("image", "label"):
                relative = row[field]
                source = sources.get(row["stem"], {}).get(field, base / relative).resolve(strict=True)
                (stage / relative).symlink_to(os.path.relpath(source, (destination / relative).parent))
        for row, image, label in additions:
            shutil.copyfile(image, stage / row["image"])
            (stage / row["label"]).write_text(label, encoding="utf-8")
        stats, by_stem = actual_stats(stage, updated)
        summary = write_metadata(stage, base, bank, updated, trace, by_stem)
        write_rows(stage / "manifest.csv", updated)
        write_rows(stage / "class_stats.csv", stats)
        ensure_new(destination)
        stage.rename(destination)
    write_rows(bank / "selection.csv", trace)
    write_rows(bank / "selection_summary.csv", summary)
    print(destination, dict(FINAL_COUNTS), flush=True)
    print("boxes", {row["class_name"]: row["class_boxes"] for row in stats if row["split"] == "all"}, flush=True)


def publish_ssd(ssd_root, base=BASE, release=RELEASE):
    ssd_base = ssd_root / base.name
    destination = ssd_root / release.name
    ensure_new(destination)
    for name in ("manifest.csv", "class_stats.csv", "data.yaml"):
        if not cmp(base / name, ssd_base / name, shallow=False):
            raise ValueError(f"SSD 보관용 v3의 메타데이터가 WSL과 다릅니다 {ssd_base / name}")
    original = {row["stem"]: row for row in base_manifest(base)}
    updated = read_rows(release / "manifest.csv")
    composites = read_rows(release / "public_school_composites.csv")
    holdouts = read_rows(release / "public_school_holdouts.csv")
    additional_stems = {r["stem"] for r in composites} | {Path(r["image"]).stem for r in holdouts}
    if (Counter(row["split"] for row in updated) != FINAL_COUNTS
            or len(additional_stems) != sum(ADDITIONAL_COUNTS.values())
            or len({row["stem"] for row in updated}) != len(updated)):
        raise ValueError(f"WSL 최종판의 이미지 수 또는 이름 오류 {release}")
    for row in updated:
        if row["stem"] not in additional_stems and row != original.get(row["stem"]):
            raise ValueError(f"보관용 v3와 선택한 기존 행이 다릅니다 {row['stem']}")
    with TemporaryDirectory(prefix=f".{destination.name}.", dir=ssd_root) as temp:
        stage = Path(temp)
        create_split_dirs(stage)
        for row in updated:
            for field in ("image", "label"):
                relative = row[field]
                if row["stem"] in additional_stems:
                    shutil.copyfile(release / relative, stage / relative)
                else:
                    source = ssd_base / relative
                    if source.is_symlink():
                        raise ValueError(f"SSD 보관용 v3의 기존 데이터가 심볼릭 링크입니다 {source}")
                    os.link(source, stage / relative)
        for path in release.iterdir():
            if path.is_file():
                shutil.copyfile(path, stage / path.name)
        ensure_new(destination)
        stage.rename(destination)
    print(destination, dict(FINAL_COUNTS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="원본 전수 보관과 분리한 균형 부분집합에 공개 보호구역 자료 100장을 더한다.")
    parser.add_argument("--ssd-root", type=Path, help="완성된 WSL 최종판을 게시할 SSD의 preprocessed 폴더")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.ssd_root is None:
        build()
    else:
        publish_ssd(args.ssd_root.resolve())
