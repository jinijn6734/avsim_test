import csv
import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[4]


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def image_label(root, split, stem, cls=3):
    image = root / "images" / split / f"{stem}.png"
    label = root / "labels" / split / f"{stem}.txt"
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image), np.full((640, 640, 3), 114, np.uint8))
    label.write_text(f"{cls} 0.5 0.5 0.2 0.1\n")
    return image, label


def test_simulation_release_excludes_public_images_and_keeps_the_five_class_labels(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "ros2_ws/src/team_07/tools"))
    module = importlib.import_module("prepare_simulation_yolo_dataset")
    base = tmp_path / "base"
    collected = tmp_path / "collected"
    output = tmp_path / "simulation_only"
    records = []
    for split in ("train", "val", "test"):
        image, label = image_label(base, split, f"sim_{split}")
        records.append(dict(split=split, source="avsim_camera", origin="manual_photo", group=split,
                            source_image=f"datasets/sim_frames/{split}/raw.png", image=str(image.relative_to(base)), label=str(label.relative_to(base)), annotation_scope="test_annotation"))
    image, label = image_label(base, "train", "public_photo")
    records.append(dict(split="train", source="wikimedia_mission", origin="avsim_sign_review", group="public",
                        source_image="datasets/public/photos/street.png", image=str(image.relative_to(base)), label=str(label.relative_to(base)), annotation_scope="test_annotation"))
    write_rows(base / "manifest.csv", records)
    original, _ = image_label(tmp_path / "seven_class", "train", "sim_train", cls=6)
    base_image = base / "images/train/sim_train.png"
    base_image.unlink()
    base_image.symlink_to(original)
    image_label(collected, "train", "pseudo", cls=2)
    write_rows(collected / "manifest.csv", [
        dict(train_included="True", run="datasets/autonomous_yolo/old_run", source_image="datasets/autonomous_yolo/old_run/raw/1.png", image=str(base_image), label=str(base / "labels/train/sim_train.txt"), label_kind="Codex_visual_review", status="existing_reviewed_train"),
        dict(train_included="True", run="datasets/autonomous_yolo/new_run", source_image="datasets/autonomous_yolo/new_run/raw/1.png", image="images/train/pseudo.png", label="labels/train/pseudo.txt", label_kind="recorded_prediction_unreviewed", status="pseudo_train"),
        dict(train_included="False", run="datasets/autonomous_yolo/new_run", source_image="datasets/autonomous_yolo/new_run/raw/2.png", image="images/review/not_in_train.png", label="", label_kind="recorded_prediction_unreviewed", status="review_unlabeled_empty"),
    ])
    module.build(base=base, collected=collected, output=output)
    config = yaml.safe_load((output / "data.yaml").read_text())
    assert config["names"] == dict(enumerate(module.EVENT_5CLASS_CLASSES))
    assert sorted(path.name for path in (output / config["train"]).glob("*.png")) == ["pseudo.png", "sim_train.png"]
    assert len(list((output / config["val"]).glob("*.png"))) == 1
    assert len(list((output / config["test"]).glob("*.png"))) == 1
    assert (output / "labels/train/sim_train.txt").read_text() == (base / "labels/train/sim_train.txt").read_text()
    assert (output / "labels/train/sim_train.txt").read_text().startswith("3 ")
    assert not (output / "images/train/sim_train.png").is_symlink()
    assert np.array_equal(cv2.imread(str(output / "images/train/sim_train.png")), cv2.imread(str(original)))
    with (output / "manifest.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert len(saved) == 4
    assert {row["source"] for row in saved} == {"avsim_camera"}
    assert not any("datasets/public" in row["source_image"] for row in saved)
    with pytest.raises(FileExistsError):
        module.build(base=base, collected=collected, output=output)
    records[1]["group"] = "train"
    write_rows(base / "manifest.csv", records)
    with pytest.raises(ValueError, match="같은 주행 그룹"):
        module.select_records(base, collected)
