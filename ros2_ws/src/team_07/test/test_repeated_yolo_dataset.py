import csv
import importlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

PROJECT = Path(__file__).resolve().parents[4]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_collected_training_release_keeps_unknown_negatives_out_and_preserves_splits(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT / "ros2_ws/src/team_07/tools"))
    module = importlib.import_module("prepare_repeated_yolo_dataset")
    source = tmp_path / "raw_source"
    previous = tmp_path / "previous"
    output = tmp_path / "release"
    manifest = []
    for split, color in (("train", 120), ("val", 7), ("test", 200)):
        (previous / "images" / split).mkdir(parents=True)
        (previous / "labels" / split).mkdir(parents=True)
        image, _ = module.letterbox_bgr(np.full((480, 640, 3), color, np.uint8))
        cv2.imwrite(str(previous / f"images/{split}/base.png"), image)
        (previous / f"labels/{split}/base.txt").write_text("")
        manifest.append(dict(split=split, image=f"images/{split}/base.png", source_image="", group="seed_765" if split == "val" else split))
    (previous / "train.txt").write_text("./images/train/base.png\n")
    (previous / "data.yaml").write_text(yaml.safe_dump(dict(train="train.txt", val="images/val", test="images/test", names=dict(enumerate(module.EVENT_5CLASS_CLASSES)))))
    write_csv(previous / "manifest.csv", manifest)
    linked = tmp_path / "seven_class/images/train/base.png"
    linked.parent.mkdir(parents=True)
    linked.write_bytes((previous / "images/train/base.png").read_bytes())
    (previous / "images/train/base.png").unlink()
    (previous / "images/train/base.png").symlink_to(linked)
    (tmp_path / "seven_class/labels/train").mkdir(parents=True)
    (tmp_path / "seven_class/labels/train/base.txt").write_text("6 0.5 0.5 0.2 0.2\n")

    def session(name, numbers):
        run = source / name
        (run / "raw").mkdir(parents=True)
        write_csv(run / "model.csv", [dict(setting="classes", value=";".join(module.EVENT_5CLASS_CLASSES)), dict(setting="model_path", value="test_teacher.onnx")])
        frames = []
        predictions = []
        for number in numbers:
            image = np.full((480, 640, 3), 1 if number == 2 else number, np.uint8)
            cv2.imwrite(str(run / f"raw/{number}.png"), image)
            scores = [] if number in (4, 5, 6) else ([0.8, 0.3] if number == 3 else [0.8])
            frame = dict(sample=str(number), camera_stamp_ns=str(number * 1000), frame_id="camera_link",
                         detection_status="missing" if number == 5 else "received" if scores else "received_empty",
                         saved_detections=str(len(scores)), raw_image=f"raw/{number}.png")
            frames.append(frame)
            for index, score in enumerate(scores):
                predictions.append(dict(sample=str(number), camera_stamp_ns="99999" if number == 10 else frame["camera_stamp_ns"], frame_id="camera_link", class_id="3", class_name="traffic_light", confidence=str(score),
                                        x1=str(20 + index * 100), y1="30", x2=str(22 if number == 9 else 60 + index * 100), y2="35" if number == 9 else "50"))
        write_csv(run / "frames.csv", frames)
        write_csv(run / "detections.csv", predictions)
        return run

    run = session("run_one", range(1, 11))
    session("round_000001_seed_765", (11,))
    reviews = tmp_path / "reviews.csv"
    write_csv(reviews, [
        dict(original=str(run / "raw/6.png"), status="visual_corrected", reviewer="Codex_visual_review", boxes=""),
        dict(original=str(run / "raw/8.png"), status="excluded_ambiguous", reviewer="Codex_visual_review", boxes=""),
    ])
    module.build(sources=(source,), previous=previous, review_files=(reviews,), output=output)
    config = yaml.safe_load((output / "data.yaml").read_text())
    assert (output / config["val"]).resolve() == previous / "images/val"
    assert (output / config["test"]).resolve() == previous / "images/test"
    train = [module.absolute(output / line) for line in (output / "train.txt").read_text().splitlines()]
    assert len(train) == len(set(train)) == 3
    assert previous / "images/train/base.png" in train
    with (output / "manifest.csv").open() as stream:
        records = {row["sample"]: row for row in csv.DictReader(stream)}
    assert records["2"]["status"] == "duplicate_pixel"
    assert records["3"]["status"] == "review_low_confidence"
    assert records["4"]["status"] == "review_unlabeled_empty"
    assert records["5"]["status"] == "review_missing_detection"
    assert records["6"]["status"] == "reviewed" and records["6"]["train_included"] == "True"
    assert records["7"]["status"] == "excluded_heldout_pixel"
    assert records["8"]["status"] == "excluded_prior_review"
    assert records["9"]["status"] == "review_tiny_object"
    assert records["10"]["status"] == "review_invalid_prediction"
    assert records["11"]["status"] == "excluded_heldout_seed"
    assert not records["4"]["label"] and not records["5"]["label"]
    assert (output / records["6"]["label"]).read_text() == ""
    assert (output / records["3"]["label"]).read_text().count("\n") == 2
    original = cv2.imread(str(run / "raw/1.png"))
    prepared = cv2.imread(str(output / records["1"]["image"]))
    assert prepared.shape == (640, 640, 3)
    assert np.array_equal(prepared[80:560], original)
    assert np.all(prepared[:80] == 114) and np.all(prepared[560:] == 114)
    box = module.label_boxes(output / records["1"]["label"])[0]
    assert np.allclose(box[1:], [20, 110, 60, 130], atol=0.001)
    with pytest.raises(FileExistsError):
        module.build(sources=(source,), previous=previous, review_files=(reviews,), output=output)
