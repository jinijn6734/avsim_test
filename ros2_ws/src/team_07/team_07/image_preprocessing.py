"""OpenCV로 이미지와 라벨을 같은 640×640 좌표계로 맞춘다."""

from dataclasses import dataclass

import cv2
import numpy as np

IMAGE_SIZE = 640
PADDING_BGR = (114, 114, 114)


def read_bgr(path):
    # 공개 라벨의 좌표는 저장된 픽셀 기준이다. EXIF만 보고 회전하지 않는다.
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다: {path}")
    return image


@dataclass(frozen=True)
class LetterboxGeometry:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int
    size: int = IMAGE_SIZE

    def transform_labels(self, text, task):
        """원본 정규화 라벨을 패딩까지 반영한 정규화 라벨로 옮긴다."""
        if task not in ("detect", "segment"):
            raise ValueError(f"지원하지 않는 라벨 작업: {task}")
        lines = []
        for row in text.splitlines():
            if not row.strip():
                continue
            fields = np.asarray(row.split(), dtype=np.float64)
            if not np.isfinite(fields).all() or fields[0] < 0 or fields[0] != int(fields[0]):
                raise ValueError(f"클래스 또는 좌표 오류: {row}")
            coords = fields[1:]
            if np.any(coords < -2e-6) or np.any(coords > 1 + 2e-6):
                raise ValueError(f"정규화 좌표 범위 오류: {row}")
            if task == "detect":
                if len(coords) != 4 or min(coords[2:]) <= 0:
                    raise ValueError(f"검출 상자 형식 오류: {row}")
                cx, cy, width, height = coords
                corners = np.array([cx - width / 2, cy - height / 2,
                                    cx + width / 2, cy + height / 2])
                if np.any(corners < -2e-6) or np.any(corners > 1 + 2e-6):
                    raise ValueError(f"이미지 밖 검출 상자: {row}")
                x0, y0, x1, y1 = np.clip(corners, 0, 1)
                values = [(x0 + x1) / 2 * self.resized_width + self.left,
                          (y0 + y1) / 2 * self.resized_height + self.top,
                          (x1 - x0) * self.resized_width,
                          (y1 - y0) * self.resized_height]
            else:
                if len(coords) < 6 or len(coords) % 2:
                    raise ValueError(f"다각형 형식 오류: {row}")
                points = np.clip(coords.reshape(-1, 2), 0, 1)
                values = (points * [self.resized_width, self.resized_height]
                          + [self.left, self.top]).ravel()
            lines.append(f"{int(fields[0])} " + " ".join(
                f"{value / self.size:.8f}" for value in values))
        return "\n".join(lines) + ("\n" if lines else "")

    def restore_boxes(self, xyxy):
        """전처리 영상에서 나온 픽셀 상자를 원본 영상 좌표로 되돌린다."""
        boxes = np.asarray(xyxy, dtype=np.float32).copy()
        boxes[..., [0, 2]] = np.clip(
            (boxes[..., [0, 2]] - self.left) * self.width / self.resized_width,
            0, self.width)
        boxes[..., [1, 3]] = np.clip(
            (boxes[..., [1, 3]] - self.top) * self.height / self.resized_height,
            0, self.height)
        return boxes

    def restore_keypoints(self, keypoints):
        """자세 좌표만 되돌린다. 신뢰도와 보이지 않는 지점의 0 좌표는 보존한다."""
        points = np.asarray(keypoints, dtype=np.float32).copy()
        missing = (points[..., :2] == 0).all(axis=-1)
        points[..., 0] = np.clip(
            (points[..., 0] - self.left) * self.width / self.resized_width,
            0, self.width)
        points[..., 1] = np.clip(
            (points[..., 1] - self.top) * self.height / self.resized_height,
            0, self.height)
        points[..., :2][missing] = 0
        return points


def letterbox_bgr(image):
    """비율을 유지해 크기를 맞추고 여백을 채운다. 결과는 YOLO용 BGR uint8이다."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("입력은 H×W×3 형태의 BGR uint8 영상이어야 합니다")
    height, width = image.shape[:2]
    if min(height, width) <= 0:
        raise ValueError("입력 영상 크기가 0입니다")
    scale = IMAGE_SIZE / max(height, width)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    left = (IMAGE_SIZE - new_width) // 2
    top = (IMAGE_SIZE - new_height) // 2
    resized = image if (new_width, new_height) == (width, height) else cv2.resize(
        image, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    processed = cv2.copyMakeBorder(
        resized, top, IMAGE_SIZE - new_height - top,
        left, IMAGE_SIZE - new_width - left,
        cv2.BORDER_CONSTANT, value=PADDING_BGR)
    geometry = LetterboxGeometry(width, height, new_width, new_height, left, top)
    return processed, geometry
