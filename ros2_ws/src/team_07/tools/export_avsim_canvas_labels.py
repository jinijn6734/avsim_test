from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

from augment_school_zone_dataset import ROOT, read_rows, write_rows, yolo_labels
from preprocess_avsim_review_images import PREPARED


REVIEWS = ROOT / "datasets/prepared/avsim_low_speed_lighting_v1/reviews_640"
AUDITS = REVIEWS.with_name("audit_640")


def canvas_boxes(row, frame):
    boxes = [tuple(map(int, item.split())) for item in row["boxes_640"].split(";") if item.strip()]
    left, top, width, height = (int(frame[k]) for k in ("left", "top", "content_width", "content_height"))
    for cls, x1, y1, x2, y2 in boxes:
        if not (0 <= cls < 5 and left <= x1 < x2 <= left + width and top <= y1 < y2 <= top + height):
            raise ValueError(f"카메라 내용 밖의 상자 {row['seed']} {row['file']} {(cls,x1,y1,x2,y2)}")
    if sum(b[0] == 4 for b in boxes) != int(row["start"]) + int(row["end"]):
        raise ValueError(f"표지 유형과 ID 4 상자 수 불일치 {row['file']}")
    return boxes


def indexed_rows(folder, frames):
    indexed = {}
    for path in sorted(folder.glob("*/*.csv")):
        for row in read_rows(path):
            key = row["seed"], row["file"]
            if key in indexed or key not in frames or path.parent.name != key[0]:
                raise ValueError(f"전처리 프레임과 검수 기록 불일치 {key}")
            indexed[key] = row
    return indexed


def save_label(path, frame, row):
    boxes = canvas_boxes(row, frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = yolo_labels(boxes, int(frame["width"]), int(frame["height"]))
    if not path.is_file() or path.read_text(encoding="utf-8") != content:
        with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
            tmp.write(content)
        Path(tmp.name).replace(path)
    return bool(boxes)


def export(images=PREPARED, reviews=REVIEWS, audits=AUDITS):
    frames = {(r["seed"], r["file"]): r for r in read_rows(images / "frames.csv")}
    first = indexed_rows(reviews, frames)
    final = indexed_rows(audits, frames)
    if final.keys() - first.keys():
        raise ValueError("재검토에 대응하는 640 기준 1차 라벨이 없습니다.")
    status = []
    for key, frame in frames.items():
        relative = Path(key[0]) / Path(key[1]).with_suffix(".txt")
        label = draft_label = ""
        state = "pending"
        if key in first:
            draft_label = Path("draft_labels") / relative
            positive = save_label(images / draft_label, frame, first[key])
            state = "draft_positive" if positive else "draft_empty"
        if key in final:
            row = final[key]
            if row["draft_boxes_640"] != first[key]["boxes_640"]:
                raise ValueError(f"재검토 뒤 1차 라벨이 바뀌었습니다 {key}")
            label = Path("labels") / relative
            positive = save_label(images / label, frame, row)
            state = "verified_positive" if positive else "verified_empty"
        status.append(dict(seed=key[0], file=key[1], split=frame["split"], image=frame["image"],
                           draft_label=draft_label, label=label, canvas_status=state))
    path = images / "label_status.csv"
    pending = path.with_suffix(".csv.tmp")
    write_rows(pending, status)
    pending.replace(path)
    print(dict(Counter(r["canvas_status"] for r in status)), flush=True)


if __name__ == "__main__":
    export()
