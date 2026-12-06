import argparse
from collections import Counter
from pathlib import Path

from augment_school_zone_dataset import ROOT, read_rows, write_rows, yolo_labels


def reviewed_rows(parts):
    grouped = {}
    for part in sorted(parts):
        for row in read_rows(part):
            key = row["seed"], row["file"]
            if key in grouped and grouped[key] != row:
                raise ValueError(f"같은 프레임의 수동 검수가 충돌합니다 {key}")
            grouped[key] = row
    return grouped


def export(raw_root, review_dir, output, previous_dir):
    previous = reviewed_rows(previous_dir.glob("*.csv"))
    sequential = reviewed_rows(review_dir.glob("*/*.csv"))
    grouped = previous | sequential

    output.mkdir(parents=True, exist_ok=True)
    index = []
    seen = set()
    for source in sorted(raw_root.rglob("raw-index.csv")):
        for raw in read_rows(source):
            file = source.parent / raw["file"]
            key = raw["seed"], file.name
            if key in seen:
                raise ValueError(f"원본 프레임 키 중복 {key}")
            seen.add(key)
            annotation = grouped.get(key)
            target = ""
            status = "pending"
            if annotation is not None:
                boxes = [tuple(map(int, v.split())) for v in filter(None, annotation["boxes"].split(";"))]
                if sum(b[0] == 4 for b in boxes) != int(annotation["start"]) + int(annotation["end"]):
                    raise ValueError(f"표지 유형 수가 다릅니다 {key}")
                target = f"{raw['seed']}/labels/{file.stem}.txt"
                path = output / target
                path.parent.mkdir(parents=True, exist_ok=True)
                content = yolo_labels(boxes, 640, 480)
                if not path.is_file() or path.read_text(encoding="utf-8") != content:
                    temporary = path.with_suffix(".tmp")
                    temporary.write_text(content, encoding="utf-8")
                    temporary.replace(path)
                status = "reviewed_positive" if boxes else "reviewed_empty"
            source_review = "sequential" if key in sequential else "earlier_visual" if key in previous else ""
            index.append(dict(seed=key[0], original=file.relative_to(ROOT).as_posix(),
                              file=key[1], label=target, status=status, source_review=source_review))
    missing = grouped.keys() - seen
    if missing:
        raise ValueError(f"원본 목록에서 찾을 수 없는 라벨 {sorted(missing)[:5]}")
    if index:
        temp_index = output / "frame_status.tmp"
        write_rows(temp_index, index)
        temp_index.replace(output / "frame_status.csv")
    print(dict(Counter(r["status"] for r in index)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="원본 해상도 기준 수동 라벨을 저장하고 미검수 프레임을 표시한다.")
    parser.add_argument("--raw-root", type=Path, default=ROOT/"datasets/sim_frames/avsim_low_speed_lighting_v1")
    parser.add_argument("--reviews", type=Path, default=ROOT/"datasets/prepared/avsim_low_speed_lighting_v1/full_reviews")
    parser.add_argument("--previous-reviews", type=Path, default=ROOT/"datasets/prepared/avsim_low_speed_lighting_v1/reviews")
    parser.add_argument("--output", type=Path, default=ROOT/"datasets/prepared/avsim_low_speed_lighting_v1/native_labels")
    options = parser.parse_args()
    export(options.raw_root.resolve(), options.reviews, options.output, options.previous_reviews)
