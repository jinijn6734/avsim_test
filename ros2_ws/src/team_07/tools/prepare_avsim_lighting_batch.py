import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from statistics import median

from augment_school_zone_dataset import BANK, ROOT, SPLITS, read_rows, write_rows
from event_detection_settings import EVENT_5CLASS_CLASSES
from export_avsim_canvas_labels import AUDITS, REVIEWS, canvas_boxes, indexed_rows
from preprocess_avsim_review_images import PREPARED


PRIOR_BANK = BANK.with_name("avsim_school_zone_sign_v2")
LIGHTING_BANK = BANK.with_name("avsim_low_speed_lighting_v1")
RAW_ROOT = ROOT / "datasets/sim_frames/avsim_low_speed_lighting_v1"
CONDITIONS = ("backlight", "side_light", "glare", "long_shadow", "shade", "ordinary")
BALANCE_IMAGES = ROOT / "datasets/preprocessed/avsim_lighting_balance_640"
BALANCE_REVIEWS = ROOT / "datasets/prepared/avsim_lighting_balance"
BALANCE_RUNS = {
    "1624736358": ("train", ROOT / "artifacts/main_m3/fresh_drive_20261127/result.json"),
    "923454466": ("test", ROOT / "artifacts/main_m3/near_roi_holdout_20261127/result.json"),
}


def prepare(prior, bank, raw_root, review_files=(), include_balance=False):
    existing = read_rows(prior / "photos.csv")
    for item in existing:
        item.setdefault("prepared_image", "")
        item.setdefault("boxes_640", "")
    seeded = {r["seed"]: r for r in read_rows(prior / "capture_split.csv")}
    if include_balance and not review_files:
        review_files = sorted(AUDITS.glob("*/*.csv")) + sorted((BALANCE_REVIEWS / "audit_640").glob("*/*.csv"))
    reviewed = [row for path in (review_files or (bank / "manual_review_640.csv",)) for row in read_rows(path)]
    canvases = {(r["seed"], r["file"]): r for r in read_rows(PREPARED / "frames.csv")}
    first_pass = indexed_rows(REVIEWS, canvases)
    audits = indexed_rows(AUDITS, canvases)
    canvas_roots = {k: PREPARED for k in canvases}
    raw_frames = {}
    index_by_seed = {}
    for entry in read_rows(bank / "seed_splits.csv"):
        seed, split = entry["seed"], entry["split"]
        if split not in SPLITS or (seed in seeded and seeded[seed]["split"] != split):
            raise ValueError(f"같은 시드의 분할 충돌 {seed}")
        if seed not in seeded:
            seeded[seed] = dict(seed=seed, split=split, policy=entry["reason"])
        manifests = list((raw_root / f"seed_{seed}").rglob("raw-index.csv"))
        for manifest in manifests:
            result = json.loads((manifest.parent / "scenario_result.json").read_text(encoding="utf-8"))
            if str(result["seed"]) != seed:
                raise ValueError(f"촬영 결과의 시드가 다릅니다 {manifest.parent}")
            for raw in read_rows(manifest):
                if raw["seed"] != seed or raw["split"] != split:
                    raise ValueError(f"원본의 시드·분할이 다릅니다 {raw['file']}")
                if (raw["low_sun"] == "True") != result["plan"]["harshLighting"]:
                    raise ValueError(f"촬영 결과와 인덱스의 조명 설정이 다릅니다 {manifest.parent}")
                path = manifest.parent / raw["file"]
                key = seed, path.name
                if key in raw_frames or not path.is_file():
                    raise ValueError(f"중복되거나 없는 원본 {key}")
                raw_frames[key] = path, raw, manifest.parent / "scenario_result.json"
        index_by_seed[seed] = split

    if include_balance:
        extra = {(r["seed"], r["file"]): r for r in read_rows(BALANCE_IMAGES / "frames.csv")}
        if extra.keys() & canvases.keys():
            raise ValueError("촬영 자료와 비율 보충 자료가 중복됩니다.")
        first_pass.update(indexed_rows(BALANCE_REVIEWS / "reviews_640", extra))
        audits.update(indexed_rows(BALANCE_REVIEWS / "audit_640", extra))
        for seed, (split, result_path) in BALANCE_RUNS.items():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            if str(result["seed"]) != seed or seed in seeded:
                raise ValueError(f"비율 보충 주행의 시드가 다르거나 겹칩니다 {seed}")
            index_by_seed[seed] = split
            seeded[seed] = dict(seed=seed, split=split, policy="독립 무미션 주행의 미사용 원본")
            for key, frame in extra.items():
                if key[0] != seed:
                    continue
                if frame["split"] != split:
                    raise ValueError(f"비율 보충 주행의 분할 불일치 {key}")
                raw = dict(frame, phase_hint="no_scenario", low_sun=str(result["plan"]["harshLighting"]),
                           review_candidate="review", heading_deg_clockwise_from_north="", speed_mps="")
                raw_frames[key] = ROOT / frame["original"], raw, result_path
                canvases[key] = frame
                canvas_roots[key] = BALANCE_IMAGES

    prior_by_stamp = {(r["seed"], r["header_sec"], r["header_nanosec"]): r for r in existing}
    visited_stamps = set()
    revised = set()
    added = []
    lighting = []
    tally = Counter()
    used = set()
    for row in reviewed:
        seed = row["seed"]
        key = seed, row["file"]
        path, raw, result_path = raw_frames[key]
        stamp = seed, raw["header_sec"], raw["header_nanosec"]
        if key in used or stamp in visited_stamps:
            raise ValueError(f"이번 검수 목록에 촬영 프레임이 중복되었습니다 {key}")
        used.add(key)
        visited_stamps.add(stamp)
        split = index_by_seed[seed]
        conditions = row["lighting"].split("|")
        if (not set(conditions).issubset(CONDITIONS) or len(conditions) != len(set(conditions))
                or ("ordinary" in conditions and len(conditions) != 1)):
            raise ValueError(f"조명 태그를 확인하세요 {key}")
        canvas = canvases[key]
        audit = audits.get(key)
        if (audit is None or key not in first_pass or audit["draft_boxes_640"] != first_pass[key]["boxes_640"]
                or any(row[field] != audit[field] for field in ("boxes_640", "start", "end", "lighting", "note"))):
            raise ValueError(f"640 PNG의 최종 경계·클래스 재검토가 필요합니다 {key}")
        prepared = canvas_roots[key] / canvas["image"]
        if not prepared.is_file() or canvas["original"] != path.relative_to(ROOT).as_posix():
            raise ValueError(f"검수한 PNG와 촬영 원본의 연결이 다릅니다 {key}")
        ids = [box[0] for box in canvas_boxes(row, canvas)]
        previous = prior_by_stamp.get(stamp)
        name = previous["stem"] if previous else f"avlight_{seed}_{Path(key[1]).stem}"
        original = path.relative_to(ROOT).as_posix()
        phases = [phase for phase in ("start", "end") if int(row[phase])]
        phase = "_and_".join(phases) if phases else raw["phase_hint"]
        photo = dict(stem=name, split=split, group=f"avsim_school_seed_{seed}", source="avsim_camera",
                          seed=seed, original=original, page=result_path.relative_to(ROOT).as_posix(),
                          boxes="", prepared_image=prepared.relative_to(ROOT).as_posix(), boxes_640=row["boxes_640"],
                          start=row["start"], end=row["end"], header_sec=stamp[1], header_nanosec=stamp[2],
                     phase=phase, estimated_gap_m="", note=row["note"])
        if previous:
            if previous["split"] != split:
                raise ValueError(f"이전 프레임의 분할이 다릅니다 {key}")
            previous.update(photo)
            revised.add(key)
        else:
            added.append(photo)
        lighting.append(dict(stem=name, split=split, seed=seed, original=original,
                             captured_low_sun=raw["low_sun"], speed_mps=raw["speed_mps"],
                             heading_deg=raw["heading_deg_clockwise_from_north"], lighting=row["lighting"],
                             note=row["note"], release_change="revised" if previous else "added"))
        for condition in conditions:
            tally[split, condition, "frames"] += 1
            for cls, n in Counter(ids).items():
                tally[split, condition, cls, "frames"] += 1
                tally[split, condition, cls, "boxes"] += n
    if include_balance and used != raw_frames.keys():
        raise ValueError(f"전수 자료 중 검토된 프레임 {len(used)} / {len(raw_frames)}")
    counts = Counter(r["split"] for r in added)
    if not added or any(counts[s]*100 != len(added)*p for s,p in zip(SPLITS, (80,5,15))):
        raise ValueError(f"추가 이미지 80/5/15 분할을 확인하세요 {counts}")
    if review_files:
        write_rows(bank / "manual_review_640.csv", reviewed)
    write_rows(bank / "photos.csv", existing + added)
    write_rows(bank / "capture_split.csv", list(seeded.values()))
    write_rows(bank / "lighting_frames.csv", lighting)
    summary = []
    for split in SPLITS:
        for condition in CONDITIONS:
            for cls, name in enumerate(EVENT_5CLASS_CLASSES):
                summary.append(dict(split=split, condition=condition, class_id=cls, class_name=name,
                                    condition_frames=tally[split,condition,"frames"],
                                    class_frames=tally[split,condition,cls,"frames"], boxes=tally[split,condition,cls,"boxes"]))
    write_rows(bank / "lighting_by_class.csv", summary)
    queue = []
    for key, (path, raw, _) in sorted(raw_frames.items()):
        stamp = key[0], raw["header_sec"], raw["header_nanosec"]
        status = ("revised" if key in revised else "this_batch" if key in used else
                  "previous_release" if stamp in prior_by_stamp else "pending")
        queue.append(dict(seed=key[0], split=raw["split"], original=path.relative_to(ROOT).as_posix(),
                          header_sec=stamp[1], header_nanosec=stamp[2], speed_mps=raw["speed_mps"],
                          captured_low_sun=raw["low_sun"], phase_hint=raw["phase_hint"],
                          review_candidate=raw["review_candidate"], review_status=status))
    write_rows(bank / "review_queue.csv", queue)
    sessions = []
    for seed, split in index_by_seed.items():
        records = [row for row in queue if row["seed"] == seed]
        if records:
            n = Counter(row["review_status"] for row in records)
            moving = [float(row["speed_mps"]) for row in records
                      if row["speed_mps"] and float(row["speed_mps"]) > 0.15]
            sessions.append(dict(seed=seed, split=split, low_sun=records[0]["captured_low_sun"],
                                 raw_frames=len(records), reviewed_this_batch=n["this_batch"],
                                 revised_previous=n["revised"], previous_release=n["previous_release"], pending=n["pending"],
                                 moving_median_mps=round(median(moving), 3) if moving else ""))
    write_rows(bank / "capture_summary.csv", sessions)
    for name in ("base_review.csv", "variants.csv", "placements.csv", "observed_signs.jpg",
                 "reference_variants.jpg", "composite_review.jpg"):
        shutil.copyfile(prior / name, bank / name)
    print("추가 원본", dict(counts), "원본 검수 상태", dict(Counter(r["review_status"] for r in queue)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="육안 검수를 마친 저속 AVSim 이미지를 5클래스 데이터에 추가한다.")
    parser.add_argument("--prior", type=Path, default=PRIOR_BANK)
    parser.add_argument("--bank", type=Path, default=LIGHTING_BANK)
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--reviews", type=Path, nargs="+", help="이번 묶음에 포함할 수동 검수 CSV")
    parser.add_argument("--include-balance", action="store_true", help="두 독립 무미션 주행의 검수 자료도 사용")
    args = parser.parse_args()
    prepare(args.prior.resolve(), args.bank.resolve(), args.raw_root.resolve(), args.reviews, args.include_balance)
