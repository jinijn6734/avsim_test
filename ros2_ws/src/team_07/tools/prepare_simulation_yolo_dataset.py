import errno
import os
import struct
from collections import Counter
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from prepare_repeated_yolo_dataset import (
    ROOT, EVENT_5CLASS_CLASSES, absolute, read_rows, relative, training_statistics, write_csv,
)

BASE = ROOT / "datasets/preprocessed/event_detection_5class_autonomous_review_20261201"
COLLECTED = ROOT / "datasets/preprocessed/event_detection_5class_collected_20261202"
OUTPUT = ROOT / "datasets/preprocessed/event_detection_5class_simulation_only_20261203"
SIMULATION_SOURCES = {
    "avsim_camera": ("datasets/sim_frames/", "datasets/sim_targets/", "datasets/autonomous_yolo/", "datasets/manual_yolo/"),
    "avsim_signal_validation": ("datasets/sim_frames/",),
    "assignment_event_examples": ("docs/assignment/events/",),
}
FIELDS = ("split", "source", "origin", "group", "source_image", "source_manifest", "input_image", "input_label", "image", "label", "label_kind")


def simulation_source(source, original):
    if source not in SIMULATION_SOURCES:
        return False
    if not relative(absolute(ROOT / original), ROOT).startswith(SIMULATION_SOURCES[source]):
        raise ValueError(f"시뮬레이션 출처와 원본 경로가 다릅니다: {source}: {original}")
    return True


def select_records(base, collected):
    selected = []
    known = {}
    for row in read_rows(base / "manifest.csv"):
        if not simulation_source(row["source"], row["source_image"]):
            continue
        selected.append(dict(split=row["split"], source=row["source"], origin=row["origin"], group=row["group"],
                             source_image=row["source_image"], source_manifest=relative(base / "manifest.csv", ROOT),
                             input_image=absolute(base / row["image"]), input_label=absolute(base / row["label"]),
                             label_kind=row.get("annotation_scope", "existing_avsim_annotation")))
    for row in read_rows(collected / "manifest.csv"):
        if row["train_included"] != "True":
            continue
        if row["run"].startswith("datasets/autonomous_yolo/"):
            group = "avsim_autonomous/" + row["run"].removeprefix("datasets/autonomous_yolo/")
        elif row["run"].startswith("datasets/manual_yolo/"):
            group = "avsim_manual/" + row["run"].removeprefix("datasets/manual_yolo/")
        else:
            raise ValueError(f"시뮬레이터 수집 실행이 아닙니다: {row['run']}")
        simulation_source("avsim_camera", row["source_image"])
        selected.append(dict(split="train", source="avsim_camera", origin=row["status"], group=group,
                             source_image=row["source_image"], source_manifest=relative(collected / "manifest.csv", ROOT),
                             input_image=absolute(collected / row["image"]), input_label=absolute(collected / row["label"]),
                             label_kind=row["label_kind"]))
    records = []
    groups = {split: set() for split in ("train", "val", "test")}
    for row in selected:
        split = row["split"]
        if split not in groups or not row["group"]:
            raise ValueError(f"분할 또는 주행 그룹이 없습니다: {row}")
        image, label = row["input_image"], row["input_label"]
        if image in known:
            if known[image] != (split, label):
                raise ValueError(f"동일 이미지가 다른 분할·라벨에 배정됐습니다: {image}")
            continue
        expected = image.parents[2] / "labels" / image.parent.name / f"{image.stem}.txt"
        if absolute(label) != absolute(expected) or not image.is_file() or not label.is_file():
            raise ValueError(f"이미지와 5클래스 라벨의 대응 오류: {image}, {label}")
        known[image] = split, label
        groups[split].add(row["group"])
        records.append(row)
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[left] & groups[right]:
            raise ValueError(f"분할 사이에 같은 주행 그룹이 있습니다: {left}/{right}")
    return records


def place_image(source, target):
    with source.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or len(header) != 24 or struct.unpack(">II", header[16:24]) != (640, 640):
        raise ValueError(f"전처리한 640×640 PNG가 아닙니다: {source}")
    if target.exists():
        raise FileExistsError(f"동일한 이미지 파일명입니다: {target.name}")
    try:
        os.link(source.resolve(strict=True), target)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
            raise
        copyfile(source, target)


def build(base=BASE, collected=COLLECTED, output=OUTPUT):
    if output.exists():
        raise FileExistsError(f"기존 데이터셋을 덮어쓰지 않습니다: {output}")
    records = select_records(base, collected)
    counts = Counter(row["split"] for row in records)
    if any(not counts[split] for split in ("train", "val", "test")):
        raise ValueError("시뮬레이션 train/val/test가 모두 필요합니다")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with TemporaryDirectory(prefix=f".{output.name}.", dir=output.parent) as temporary:
        stage = Path(temporary) / "release"
        for split in ("train", "val", "test"):
            (stage / "images" / split).mkdir(parents=True)
            (stage / "labels" / split).mkdir(parents=True)
        for row in records:
            image_name = f"images/{row['split']}/{row['input_image'].name}"
            label_name = f"labels/{row['split']}/{row['input_image'].stem}.txt"
            place_image(row["input_image"], stage / image_name)
            copyfile(row["input_label"], stage / label_name)
            manifest.append(dict(row, input_image=relative(row["input_image"], ROOT), input_label=relative(row["input_label"], ROOT), image=image_name, label=label_name))
        statistics = []
        for split in ("train", "val", "test"):
            paths = sorted((stage / "images" / split).glob("*.png"))
            boxes, negatives = training_statistics(paths)
            for cls, name in enumerate(EVENT_5CLASS_CLASSES):
                statistics.append(dict(split=split, images=len(paths), negative_images=negatives, class_id=cls, class_name=name, boxes=boxes[cls]))
        names = "".join(f"  {cls}: {name}\n" for cls, name in enumerate(EVENT_5CLASS_CLASSES))
        (stage / "data.yaml").write_text(f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}", encoding="utf-8")
        write_csv(stage / "manifest.csv", manifest, FIELDS)
        write_csv(stage / "class_stats.csv", statistics, ("split", "images", "negative_images", "class_id", "class_name", "boxes"))
        source_counts = Counter((row["split"], row["source"]) for row in records)
        pseudo_count = sum(row["origin"] == "pseudo_train" for row in records)
        write_csv(stage / "source_stats.csv", [dict(split=split, source=source, images=count) for (split, source), count in sorted(source_counts.items())], ("split", "source", "images"))
        (stage / "README.egm.md").write_text(
            "# AVSim 이미지만 사용하는 5클래스 데이터셋\n\n작성 기준: 2026-12-03 KST. 실제 AVSim 수집 카메라, 그 영상의 기존 밝기·크롭 변형, 과제의 AVSim 이벤트 예시와 신호 확인 영상만 편입했다. 외부 실제 도로·표지판 사진은 제외했다. `origin`에 avsim이라는 말이 있는지로 고르지 않고 출처 태그와 원본 경로를 함께 확인한다.\n\n"
            f"| 분할 | 이미지 |\n|---|---:|\n| train | {counts['train']:,} |\n| val | {counts['val']:,} |\n| test | {counts['test']:,} |\n\n"
            "기존 주행 단위 분할을 유지하고 새로운 수집의 확정 편입 프레임은 train에만 추가했다. 기존에 포함된 보정 96장의 중복을 제거했고 검수 대기 이미지는 편입하지 않았다. 세 분할의 주행 그룹 교집합은 없다.\n\n"
            "이미지는 이미 전처리된 640×640 PNG다. 같은 파일시스템에서는 픽셀 파일을 하드링크하고, 지원하지 않으면 복사한다. 라벨은 5클래스 데이터셋의 실제 라벨을 복사한다. 이미지 링크의 과거 원본 위치에서 라벨을 다시 찾지 않는다. 새 data.yaml의 세 images 디렉터리에는 허용된 시뮬레이션 이미지만 있으므로 혼합 데이터셋의 전체 디렉터리를 학습하지 않는다.\n\n"
            f"클래스 순서는 person, car, traffic_cone, traffic_light, school_zone_sign이다. 자동 수집의 {pseudo_count:,}장은 이전에 선별한 모델 예측이며 전수 검수 정답과 구분한다. 기존 주석에도 과제 예시의 부분 라벨이 포함된다. 이번 구성 변경은 원본을 새로 전수 주석하거나 최신 모델로 다시 라벨링한 작업이 아니다.\n\n"
            "`class_stats.csv`에서 각 분할의 클래스별 정답 상자 수를 확인한다. val/test에 정답이 없는 클래스의 검출률·AP는 해당 분할로 측정할 수 없으며 전체 평균을 5클래스 모두의 성능으로 해석하지 않는다. `manifest.csv`는 원본·기존 라벨·주행 그룹·자동 라벨 여부를, `source_stats.csv`는 편입 출처를 기록한다.\n\n"
            "학습 기본 코드는 `ros2_ws/src/team_07/tools/finetune_yolo.py`이고 입력은 이 폴더의 data.yaml이다. 준비 작업은 학습을 실행하지 않는다. 기존 데이터셋·가중치와 주행용 모델은 보존한다.\n",
            encoding="utf-8",
        )
        stage.rename(output)
    print(f"AVSim 전용 구성 완료: train={counts['train']}, val={counts['val']}, test={counts['test']}\n{output / 'data.yaml'}", flush=True)
    return output


if __name__ == "__main__":
    build()
