import csv
import hashlib
import math
import os
import re
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import cv2
import yaml

from augment_school_zone_dataset import ROOT, read_rows, yolo_labels
from event_detection_settings import EVENT_5CLASS_CLASSES
from team_07.image_preprocessing import letterbox_bgr, read_bgr

SOURCES = (ROOT / "datasets/autonomous_yolo", ROOT / "datasets/manual_yolo")
PREVIOUS = ROOT / "datasets/preprocessed/event_detection_5class_autonomous_review_20261201"
REVIEW_FILES = (ROOT / "datasets/prepared/avsim_autonomous_review_20261201/reviews.csv",)
OUTPUT = ROOT / "datasets/preprocessed/event_detection_5class_collected_20261202"
PSEUDO_CONFIDENCE = 0.50
MIN_SHORT_SIDE = 3.0
MIN_LONG_SIDE = 6.0
MANIFEST_FIELDS = (
    "source_image", "run", "seed", "sample", "camera_stamp_ns", "frame_id", "detection_status",
    "status", "label_kind", "reviewer", "train_included", "image", "label", "boxes",
    "min_confidence", "model_path", "duplicate_of", "reason",
)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def relative(path, root):
    return Path(os.path.relpath(path, root)).as_posix()


def absolute(path):
    return Path(os.path.abspath(path))


def save_image(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise OSError(f"전처리 이미지 저장 실패: {path}")


def image_digest(image):
    return hashlib.blake2b(image.tobytes(), digest_size=16).digest()


def label_boxes(path):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(math.isfinite(value) for value in values):
            raise ValueError(f"라벨 형식 오류: {path}")
        cls, x, y, w, h = values
        if (not cls.is_integer() or not 0 <= cls < len(EVENT_5CLASS_CLASSES)
                or min(x, y, w, h) < 0 or max(x, y, w, h) > 1 or min(w, h) <= 0):
            raise ValueError(f"라벨 클래스 오류: {path}")
        corners = ((x-w/2)*640, (y-h/2)*640, (x+w/2)*640, (y+h/2)*640)
        if min(corners) < -0.002 or max(corners) > 640.002:
            raise ValueError(f"이미지 밖 라벨 좌표: {path}")
        boxes.append((int(cls), *(min(640.0, max(0.0, value)) for value in corners)))
    yolo_labels(boxes, 640, 640)
    return boxes


def previous_inputs(previous):
    config = yaml.safe_load((previous / "data.yaml").read_text(encoding="utf-8"))
    if config["names"] != dict(enumerate(EVENT_5CLASS_CLASSES)):
        raise ValueError("기존 5클래스의 순서가 다릅니다")
    base = absolute(previous / config.get("path", "."))
    train = [absolute(base / line.strip()) for line in (base / config["train"]).read_text().splitlines() if line.strip()]
    if len(set(train)) != len(train):
        raise ValueError("기존 train 목록에 중복 경로가 있습니다")
    splits = {name: absolute(base / config[name]) for name in ("val", "test")}
    if any(not path.is_dir() for path in splits.values()):
        raise FileNotFoundError("기존 val/test 디렉터리가 없습니다")
    return train, splits, read_rows(previous / "manifest.csv")


def training_statistics(paths, output=None, stage=None):
    boxes = Counter()
    negatives = 0
    for path in paths:
        label = path.parents[2] / "labels" / path.parent.name / f"{path.stem}.txt"
        if stage is not None:
            label = stage / label.relative_to(output)
        if stage is None and not path.is_file():
            raise FileNotFoundError(f"학습 이미지가 없습니다: {path}")
        parsed = label_boxes(label)
        boxes.update(box[0] for box in parsed)
        negatives += not parsed
    return boxes, negatives


def recorded_boxes(rows, frame):
    boxes = []
    scores = []
    for row in rows:
        if row["camera_stamp_ns"] != frame["camera_stamp_ns"] or row["frame_id"] != frame["frame_id"]:
            return [], [], "detection_header_mismatch"
        cls = int(row["class_id"])
        score = float(row["confidence"])
        coordinates = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
        if (not all(math.isfinite(value) for value in (score, *coordinates)) or not 0 <= score <= 1
                or not 0 <= cls < len(EVENT_5CLASS_CLASSES) or row["class_name"] != EVENT_5CLASS_CLASSES[cls]):
            return [], [], "invalid_prediction"
        box = (cls, *coordinates)
        try:
            yolo_labels([box], 640, 480)
        except ValueError:
            return [], [], "invalid_prediction_geometry"
        boxes.append(box)
        scores.append(score)
    return boxes, scores, ""


def collect_records(sources, reviews):
    records = []
    snapshots = []
    for source in sources:
        for index_path in sorted(source.rglob("frames.csv")):
            run = index_path.parent
            metadata_path = run / "model.csv"
            metadata = {row["setting"]: row["value"] for row in read_rows(metadata_path)}
            if metadata.get("classes") != ";".join(EVENT_5CLASS_CLASSES):
                raise ValueError(f"저장 검출기의 5클래스가 다릅니다: {run}")
            detections = defaultdict(list)
            for row in read_rows(run / "detections.csv"):
                detections[row["sample"]].append(row)
            frames = read_rows(index_path)
            samples = [row["sample"] for row in frames]
            if len(samples) != len(set(samples)):
                raise ValueError(f"중복 샘플 번호: {run}")
            seed_match = re.search(r"_seed_(\d+)$", run.name)
            seed = seed_match.group(1) if seed_match else ""
            snapshots.append(dict(run=relative(run, ROOT), seed=seed, frame_rows=len(frames), saved_rows=sum(bool(row.get("raw_image")) for row in frames), model_path=metadata.get("model_path", "")))
            for frame in frames:
                if not frame.get("raw_image"):
                    continue
                original = (run / frame["raw_image"]).resolve()
                if not original.is_relative_to(run.resolve()) or not original.is_file():
                    raise FileNotFoundError(f"원본 이미지가 없거나 수집 폴더 밖입니다: {original}")
                boxes, scores, invalid = recorded_boxes(detections[frame["sample"]], frame)
                if len(boxes) != int(frame.get("saved_detections") or 0) and not invalid:
                    invalid = "prediction_count_mismatch"
                review = reviews.get(original)
                if review is not None:
                    status = "reviewed" if review["status"] == "visual_corrected" else "excluded_prior_review"
                elif frame["detection_status"] not in ("received", "received_empty"):
                    status = "review_missing_detection"
                elif invalid:
                    status = "review_invalid_prediction"
                elif not boxes:
                    status = "review_unlabeled_empty"
                elif min(scores) < PSEUDO_CONFIDENCE:
                    status = "review_low_confidence"
                elif any(min(box[3]-box[1], box[4]-box[2]) < MIN_SHORT_SIDE or max(box[3]-box[1], box[4]-box[2]) < MIN_LONG_SIDE for box in boxes):
                    status = "review_tiny_object"
                else:
                    status = "pseudo_train"
                if status == "reviewed":
                    boxes = [tuple([int(item.split()[0]), *map(float, item.split()[1:])]) for item in review["boxes"].split(";") if item]
                    yolo_labels(boxes, 640, 480)
                records.append(dict(original=original, run=run, seed=seed, frame=frame, boxes=boxes, scores=scores,
                                    status=status, review=review, model_path=metadata.get("model_path", ""), reason=invalid))
    return sorted(records, key=lambda item: (0 if item["status"] == "reviewed" else 1 if item["status"] == "pseudo_train" else 2, str(item["original"]))), snapshots


def write_config(path, output, splits, train):
    names = "".join(f"  {index}: {name}\n" for index, name in enumerate(EVENT_5CLASS_CLASSES))
    path.write_text(f"train: {train}\nval: {relative(splits['val'], output)}\ntest: {relative(splits['test'], output)}\nnames:\n{names}", encoding="utf-8")


def build(sources=SOURCES, previous=PREVIOUS, review_files=REVIEW_FILES, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"기존 출력은 덮어쓰지 않습니다: {output}")
    train, splits, base_manifest = previous_inputs(previous)
    base_statistics = training_statistics(train)
    reviews = {}
    for path in review_files:
        for row in read_rows(path):
            original = (ROOT / row["original"]).resolve()
            if original in reviews:
                raise ValueError(f"중복 검수 기록: {original}")
            reviews[original] = row
    records, snapshots = collect_records(sources, reviews)
    if not records:
        raise ValueError("전처리할 수집 이미지가 없습니다")
    existing = {}
    for row in base_manifest:
        if row["split"] == "train" and row.get("source_image"):
            existing[(ROOT / row["source_image"]).resolve()] = absolute(previous / row["image"])
    heldout_groups = {row["group"] for row in base_manifest if row["split"] in ("val", "test")}
    canonical = {}
    for name, directory in splits.items():
        for path in sorted(directory.glob("*.png")):
            canonical[image_digest(read_bgr(path))] = dict(kind="heldout", source=str(path), image=path, label=path.parents[2] / "labels" / name / f"{path.stem}.txt")
    print(f"원본 {len(records)}장, 주행 {len(snapshots)}개. 기존 train {len(train)}장과 val/test를 보존합니다.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    new_train = []
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary, ThreadPoolExecutor(max_workers=4) as pool:
        stage = Path(temporary) / "release"
        pending = deque()
        for subdir in ("images/train", "labels/train", "images/review", "labels/review"):
            (stage / subdir).mkdir(parents=True)
        for number, item in enumerate(records, 1):
            original = item["original"]
            raw = read_bgr(original)
            if raw.shape != (480, 640, 3):
                raise ValueError(f"640×480 원본이 아닙니다: {original}")
            image, geometry = letterbox_bgr(raw)
            digest = image_digest(image)
            status = item["status"]
            frame = item["frame"]
            row = dict.fromkeys(MANIFEST_FIELDS, "")
            row.update(source_image=relative(original, ROOT), run=relative(item["run"], ROOT), seed=item["seed"],
                       sample=frame["sample"], camera_stamp_ns=frame["camera_stamp_ns"], frame_id=frame["frame_id"],
                       detection_status=frame["detection_status"], status=status, train_included=False,
                       label_kind="Codex_visual_review" if status == "reviewed" else "recorded_prediction_unreviewed",
                       reviewer=item["review"]["reviewer"] if item["review"] else "none",
                       boxes=len(item["boxes"]), min_confidence=f"{min(item['scores']):.8f}" if item["scores"] else "",
                       model_path=item["model_path"], reason=item["reason"])
            prior = canonical.get(digest)
            if prior is not None:
                row.update(status="excluded_heldout_pixel" if prior["kind"] == "heldout" else "duplicate_pixel",
                           image=relative(prior["image"], output), label=relative(prior["label"], output) if prior["label"] else "", duplicate_of=prior["source"])
            elif original in existing:
                prepared = existing[original]
                target_label = prepared.parents[2] / "labels" / prepared.parent.name / f"{prepared.stem}.txt"
                if not prepared.is_file() or not target_label.is_file() or prepared not in train:
                    raise ValueError(f"기존 검수 이미지 참조 오류: {prepared}")
                if image_digest(read_bgr(prepared)) != digest:
                    raise ValueError(f"기존 전처리 픽셀과 다릅니다: {prepared}")
                row.update(status="existing_reviewed_train", train_included=True, image=relative(prepared, output), label=relative(target_label, output))
                canonical[digest] = dict(kind="existing_train", source=row["source_image"], image=prepared, label=target_label)
            else:
                if item["seed"] and any(re.search(rf"(?<!\d){item['seed']}(?!\d)", group) for group in heldout_groups):
                    row["status"] = "excluded_heldout_seed"
                accepted = row["status"] in ("reviewed", "pseudo_train")
                split = "train" if accepted else "review"
                identifier = re.sub(r"[^A-Za-z0-9_]", "_", relative(item["run"], ROOT / "datasets"))
                stem = f"{identifier}_{int(frame['sample']):06d}"
                image_name = f"images/{split}/{stem}.png"
                label_name = f"labels/{split}/{stem}.txt"
                pending.append(pool.submit(save_image, stage / image_name, image))
                if len(pending) >= 8:
                    pending.popleft().result()
                label_name = label_name if item["boxes"] or row["status"] == "reviewed" else ""
                if label_name:
                    text = geometry.transform_labels(yolo_labels(item["boxes"], 640, 480), "detect")
                    (stage / label_name).write_text(text, encoding="utf-8")
                    transformed = label_boxes(stage / label_name)
                    restored = geometry.restore_boxes([box[1:] for box in transformed]) if transformed else []
                    if len(restored) and max(abs(float(value)-expected) for actual, box in zip(restored, item["boxes"]) for value, expected in zip(actual, box[1:])) > 0.001:
                        raise ValueError(f"라벨 좌표 역변환 오류: {stem}")
                row.update(image=image_name, label=label_name, train_included=accepted)
                if accepted:
                    new_train.append(output / image_name)
                canonical[digest] = dict(kind="new_train" if accepted else "review", source=row["source_image"], image=output / image_name, label=output / label_name if label_name else None)
            manifest.append(row)
            if number % 500 == 0 or number == len(records):
                print(f"전처리 {number}/{len(records)}; 신규 train {len(new_train)}장", flush=True)
        for future in pending:
            future.result()
        merged = train + new_train
        if len(merged) != len(set(merged)):
            raise ValueError("합친 train 목록에 중복 경로가 있습니다")
        for name, paths in (("train.txt", merged), ("train_base.txt", train)):
            (stage / name).write_text("".join(f"./{relative(path, output)}\n" for path in paths), encoding="utf-8")
        write_config(stage / "data.yaml", output, splits, "train.txt")
        write_config(stage / "data_base.yaml", output, splits, "train_base.txt")
        write_csv(stage / "manifest.csv", manifest, MANIFEST_FIELDS)
        queue = [row for row in manifest if row["status"].startswith("review_") or row["status"] == "excluded_prior_review"]
        write_csv(stage / "review_queue.csv", queue, MANIFEST_FIELDS)
        write_csv(stage / "sessions.csv", snapshots, ("run", "seed", "frame_rows", "saved_rows", "model_path"))
        statistics = []
        for name, paths in (("base_train", train), ("new_train", new_train)):
            boxes, negatives = base_statistics if name == "base_train" else training_statistics(paths, output, stage)
            for cls, class_name in enumerate(EVENT_5CLASS_CLASSES):
                statistics.append(dict(part=name, images=len(paths), negative_images=negatives, class_id=cls, class_name=class_name, boxes=boxes[cls]))
        write_csv(stage / "class_stats.csv", statistics, ("part", "images", "negative_images", "class_id", "class_name", "boxes"))
        statuses = Counter(row["status"] for row in manifest)
        started = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")
        table = "\n".join(f"| {status} | {count} |" for status, count in sorted(statuses.items()))
        (stage / "README.egm.md").write_text(
            f"# 수집 영상의 5클래스 학습 데이터\n\n작성: {started}. 원본 {len(records):,}장, 수집 주행 {len(snapshots)}개를 읽었다. 원본과 기존 출력은 보존한다.\n\n"
            f"기본 train은 기존 전체 train {len(train):,}장과 신규 {len(new_train):,}장, 합계 **{len(merged):,}장**이다. 클래스 순서는 {', '.join(EVENT_5CLASS_CLASSES)}다. 기존 val/test 경로는 유지하고 새 수집은 train에만 배정한다. 같은 주행·시드는 val/test에 추가하지 않으며 기존 평가 그룹과 같은 시드, 평가 영상과 동일한 픽셀은 제외한다.\n\n"
            "## 라벨의 의미\n\n기존 Codex 보정 라벨을 우선 사용한다. 새 자동 라벨은 저장된 YOLO 예측이며 사람이 전수 검수한 정답이 아니다. 모델이 놓친 물체가 남아 있을 수 있고 학습 후 성능 향상은 별도 시험으로 확인해야 한다.\n\n"
            f"검출 header·개수가 맞고 모든 상자의 confidence가 {PSEUDO_CONFIDENCE:.2f} 이상이며 짧은 변 {MIN_SHORT_SIDE:g}px·긴 변 {MIN_LONG_SIDE:g}px 이상인 양성 프레임을 신규 train으로 사용한다. 낮은 신뢰도 상자만 지워 해당 물체를 배경으로 학습시키지 않고 사진 전체를 검수 대기로 둔다. 자동 검출 0개·결과 미수신 사진에는 배경 정답을 만들지 않는다. 기존 검수로 확인한 음성만 빈 라벨로 학습한다.\n\n"
            "원본 BGR uint8을 OpenCV로 640×640에 letterbox하고 라벨도 함께 변환했다. 640×480 원본은 위아래 회색 80px을 넣는다. RGB 변환·텐서 정규화는 YOLO에서 한 번 수행한다. 공통 변환은 원본 픽셀을 유지하며 라벨 역변환 오차 0.001px 이하를 확인했다. 완전히 같은 수집 픽셀은 BLAKE2b로 묶어 새 자료를 중복 편입하지 않는다.\n\n"
            "| 처리 상태 | 원본 수 |\n|---|---:|\n" + table + "\n\n"
            "## 출력과 실행\n\n`images/train`, `labels/train`은 신규 학습 자료다. `images/review`, `labels/review`는 검수 대기 영상과 존재하는 예측 초안이며 학습 목록에 넣지 않는다. 중복 영상은 기존 전처리 파일을 참조한다. `manifest.csv`는 모든 원본의 처리·출처·자동 라벨 여부, `sessions.csv`는 수집 단위, `review_queue.csv`는 보류 사유를 보존한다. `class_stats.csv`는 실제 기본·신규 train 통계다.\n\n"
            "`data.yaml`은 자동 라벨 포함 학습용이고 `data_base.yaml`은 새 자동 라벨을 제외한 기존 전체 train 비교용이다. 기존 자료를 복제하지 않으므로 이전 데이터셋과 공개 5클래스 데이터셋도 함께 보관한다.\n\n"
            "학습 코드는 `ros2_ws/src/team_07/tools/finetune_yolo.py`다. 기존 실행 명령으로 새 기본 데이터가 적용되며 학습 실행은 사용자에게 맡긴다. 코스 좌표·진행률·미션 배치는 학습 입력으로 넣지 않는다. 새 수집을 반영하려면 준비 코드의 OUTPUT과 학습 코드의 DATA_YAML을 새 버전으로 맞춰 다시 준비한다. 이미 생성된 출력은 덮어쓰지 않는다.\n",
            encoding="utf-8",
        )
        stage.rename(output)
    print(f"완료: train {len(merged)}장, 신규 {len(new_train)}장, 검수 대기 {len(queue)}장\n{output / 'data.yaml'}", flush=True)
    return output


if __name__ == "__main__":
    build()
