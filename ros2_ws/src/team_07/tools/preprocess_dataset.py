#!/usr/bin/env python3
"""Apply one 640x640 OpenCV letterbox to prepared images and YOLO labels."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from shutil import disk_usage

import cv2


PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE))

from team_07.image_preprocessing import IMAGE_SIZE, letterbox_bgr, read_bgr  # noqa: E402


PREPARED = ROOT / "datasets/prepared"
PREPROCESSED = ROOT / "datasets/preprocessed"
PNG_COMPRESSION = 3
PROGRESS_EVERY = 500
SAVE_RESERVE_BYTES = 8 * 1024 * 1024
SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}


@dataclass(frozen=True)
class Item:
    group: str
    image: Path
    output_image: Path
    # source label, output label, task, class count
    labels: tuple[tuple[Path, Path, str, int], ...] = ()


@dataclass
class Stats:
    image_count: int = 0
    label_count: int = 0
    input_bytes: int = 0
    tasks: dict[str, int] = field(default_factory=dict)


def disk_bytes(path: Path) -> int:
    result = subprocess.run(
        ["du", "-s", "-B1", str(path)], check=True, capture_output=True, text=True
    )
    return int(result.stdout.split()[0])


def images(folder: Path) -> list[Path]:
    return sorted(path for path in folder.rglob("*")
                  if path.is_file() and path.suffix.lower() in SUFFIXES)


def make_items() -> list[Item]:
    items: list[Item] = []
    for group, splits, task, class_count in (
        ("detection", ("train", "val", "test"), "detect", 4),
        ("road_segmentation", ("train", "val"), "segment", 1),
    ):
        source = PREPARED / group
        output = PREPROCESSED / group
        for split in splits:
            image_root = source / "images" / split
            label_root = source / "labels" / split
            for image in images(image_root):
                relative = image.relative_to(image_root)
                source_label = label_root / relative.with_suffix(".txt")
                if not source_label.is_file():
                    raise FileNotFoundError(f"원본 라벨 파일이 없습니다: {source_label}")
                items.append(Item(
                    group, image,
                    output / "images" / split / relative.with_suffix(".png"),
                    ((source_label,
                      output / "labels" / split / relative.with_suffix(".txt"),
                      task, class_count),),
                ))

    source = PREPARED / "school_zone_drafts"
    output = PREPROCESSED / "school_zone_drafts"
    for image in images(source / "images"):
        relative = image.relative_to(source / "images")
        labels = []
        for folder, task in (("labels_sign", "detect"), ("labels_road", "segment")):
            label = source / folder / relative.with_suffix(".txt")
            if label.is_file():
                labels.append((label, output / folder / relative.with_suffix(".txt"), task, 1))
        items.append(Item("school_zone_drafts", image,
                          output / "images" / relative.with_suffix(".png"), tuple(labels)))

    source = ROOT / "docs/assignment/events"
    output = PREPROCESSED / "docs_samples/images"
    for image in images(source):
        items.append(Item("docs_samples", image,
                          output / image.relative_to(source).with_suffix(".png")))
    return items


def save(path: Path, payload: bytes) -> None:
    if path.is_symlink():
        raise RuntimeError(f"출력 경로가 심볼릭 링크입니다: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(payload) + SAVE_RESERVE_BYTES > disk_usage(path.parent).free:
        raise RuntimeError(f"남은 디스크 공간이 부족합니다: {path}")
    try:
        path.write_bytes(payload)
    except OSError as error:
        raise RuntimeError(f"출력 저장 실패: {path}: {error}") from error


def check_classes(text: str, class_count: int, path: Path) -> None:
    for row in text.splitlines():
        if not row.strip():
            continue
        try:
            class_id = int(row.split()[0])
        except (ValueError, IndexError) as error:
            raise ValueError(f"클래스 ID 오류: {path}: {row}") from error
        if not 0 <= class_id < class_count:
            raise ValueError(f"클래스 ID 범위 오류(0~{class_count - 1}): {path}: {row}")


def process(item: Item, stats: dict[str, Stats]) -> None:
    image = read_bgr(item.image)
    processed, geometry = letterbox_bgr(image)
    ok, encoded = cv2.imencode(
        ".png", processed, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION]
    )
    if not ok:
        raise RuntimeError(f"PNG 저장용 인코딩 실패: {item.image}")
    save(item.output_image, encoded.tobytes())

    group = stats[item.group]
    group.image_count += 1
    group.input_bytes += item.image.stat().st_size
    for source, output, task, class_count in item.labels:
        text = source.read_text(encoding="utf-8")
        check_classes(text, class_count, source)
        transformed = geometry.transform_labels(text, task)
        save(output, transformed.encode("utf-8"))
        group.label_count += 1
        group.input_bytes += source.stat().st_size
        group.tasks[task] = group.tasks.get(task, 0) + 1


def yaml_with_output_path(source: Path, output: Path) -> bytes:
    text = source.read_text(encoding="utf-8")
    lines = text.splitlines()
    found = False
    result = []
    for line in lines:
        if line.startswith("path:"):
            result.append(f"path: {output}")
            found = True
        else:
            result.append(line)
    if not found:
        result.insert(0, f"path: {output}")
    return ("\n".join(result) + "\n").encode("utf-8")


def report(stats: dict[str, Stats], group_sizes: dict[str, int], input_items: int,
           project_before: int, project_after: int, output_before: int,
           output_after: int, old_readme_bytes: int) -> str:
    lines = [
        "# OpenCV 이미지·라벨 전처리",
        "",
        f"원본에서 이미지를 읽어 {IMAGE_SIZE}×{IMAGE_SIZE}로 비율을 유지하며 맞추고, 남는 영역을 BGR `(114, 114, 114)`로 채웠습니다. 각 YOLO 라벨에도 이미지와 같은 좌표 변환을 적용했습니다. PNG 압축 수준은 {PNG_COMPRESSION}입니다.",
        "",
        "| 자료 | 이미지 수 | 라벨 파일 수 | 원본 이미지·라벨 크기 | 전처리 후 크기 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("detection", "road_segmentation", "school_zone_drafts", "docs_samples"):
        value = stats[name]
        tasks = ", ".join(f"{key} {count}" for key, count in sorted(value.tasks.items())) or "없음"
        lines.append(
            f"| `{name}` | {value.image_count:,} | {value.label_count:,} ({tasks}) | "
            f"{value.input_bytes:,} bytes | {group_sizes[name]:,} bytes |"
        )
    lines.extend([
        "",
        f"- 입력: {input_items:,} images",
        f"- 프로젝트 사용량: {project_before - old_readme_bytes:,} → {project_after - old_readme_bytes:,} bytes (보고서 제외)",
        f"- 전처리 폴더: {output_before - old_readme_bytes:,} → {output_after - old_readme_bytes:,} bytes (보고서 제외)",
        f"- 전처리 자료 증가량: {output_after - output_before:,} bytes",
        "",
        "## 데이터 범위",
        "",
        "- 객체 검출과 도로 분할은 각각 원본 분할 및 data.yaml의 class names를 유지하고, data.yaml의 path만 전처리 폴더로 지정합니다.",
        "- 보호구역 초안의 `labels_sign` 상자와 `labels_road` 다각형은 별도로 변환합니다. 두 라벨을 합치지 않습니다.",
        "- 과제 이미지 9장은 전처리만 하며 라벨을 만들지 않습니다. 전처리나 보고서 생성을 위해 원본은 수정하지 않습니다.",
        "- 재실행할 때 전처리 결과를 입력으로 쓰지 않고 매번 원본 이미지를 다시 읽어 갱신합니다. 모델 학습은 실행하지 않습니다.",
        "- 보호구역 주석은 검수된 정답이 아닌 초안입니다.",
        "- 검출 val/test의 자동 라벨과 일반 도로 다각형의 근사 오차는 원본 준비본의 제한을 유지합니다.",
        "- 입력 설정: [검출](detection/data.yaml), [일반 도로](road_segmentation/data.yaml). [처리 원리와 실행 방법](../../docs/image-preprocessing.md).",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    cv2.setNumThreads(2)
    PREPROCESSED.mkdir(parents=True, exist_ok=True)
    report_path = PREPROCESSED / "README.md"
    old_readme_bytes = disk_bytes(report_path) if report_path.is_file() else 0
    project_before = disk_bytes(ROOT)
    output_before = disk_bytes(PREPROCESSED)

    items = make_items()
    stats = {name: Stats() for name in
             ("detection", "road_segmentation", "school_zone_drafts", "docs_samples")}
    for index, item in enumerate(items, start=1):
        process(item, stats)
        if index % PROGRESS_EVERY == 0:
            print(f"전처리: {index:,}/{len(items):,}", flush=True)

    for group in ("detection", "road_segmentation"):
        source_yaml = PREPARED / group / "data.yaml"
        output_root = PREPROCESSED / group
        save(output_root / "data.yaml", yaml_with_output_path(source_yaml, output_root))

    for name in ("classes_sign.txt", "classes_road.txt"):
        save(PREPROCESSED / "school_zone_drafts" / name,
             (PREPARED / "school_zone_drafts" / name).read_bytes())

    group_sizes = {name: disk_bytes(PREPROCESSED / name) for name in stats}
    project_after = disk_bytes(ROOT)
    output_after = disk_bytes(PREPROCESSED)
    text = report(stats, group_sizes, len(items), project_before, project_after,
                  output_before, output_after, old_readme_bytes)
    save(report_path, text.encode("utf-8"))
    print(f"전처리 완료: {len(items):,} images; {project_after:,} bytes before README", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"전처리 실패: {error}", file=sys.stderr, flush=True)
        raise
