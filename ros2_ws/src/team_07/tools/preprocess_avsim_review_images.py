from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from augment_school_zone_dataset import ROOT, letterbox_bgr, read_bgr, read_rows, write_rows


CAPTURES = ROOT / "datasets/sim_frames/avsim_low_speed_lighting_v1"
PREPARED = ROOT / "datasets/preprocessed/avsim_low_speed_lighting_v1_640"


def prepare(raw_root=CAPTURES, output=PREPARED):
    seen = set()
    rows = []
    manifests = sorted(raw_root.rglob("raw-index.csv"),
                       key=lambda p: ("seed_543889273" not in p.parts, p))
    for manifest in manifests:
        captures = read_rows(manifest)
        for item in captures:
            source = manifest.parent / item["file"]
            key = item["seed"], source.name
            if key in seen:
                raise ValueError(f"중복 원본 {key}")
            seen.add(key)
            frame = read_bgr(source)
            image, geo = letterbox_bgr(frame)
            if (geo.width, geo.height) != (640, 480):
                raise ValueError(f"AVSim 카메라 해상도가 다릅니다 {source}")
            path = output / "images" / item["seed"] / source.name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as tmp:
                    pending = Path(tmp.name)
                try:
                    if not cv2.imwrite(str(pending), image, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
                        raise OSError(f"PNG 기록 실패 {path}")
                    pending.replace(path)
                finally:
                    pending.unlink(missing_ok=True)
            if not np.array_equal(image, read_bgr(path)):
                raise ValueError(f"학습 픽셀이 원본 전처리와 다릅니다 {path}")
            rows.append(dict(seed=key[0], file=key[1], split=item["split"],
                             original=source.relative_to(ROOT), image=path.relative_to(output),
                             width=geo.size, height=geo.size, left=geo.left, top=geo.top,
                             content_width=geo.resized_width, content_height=geo.resized_height))
        if captures:
            print(captures[0]["seed"], len(captures), flush=True)
    if not rows:
        raise ValueError(f"촬영 원본을 찾을 수 없습니다 {raw_root}")
    pending_index = output / "frames.csv.tmp"
    write_rows(pending_index, sorted(rows, key=lambda r: (r["seed"], r["file"])))
    pending_index.replace(output / "frames.csv")
    print(f"전처리 PNG 픽셀 일치 {len(rows)}장", flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    prepare()
