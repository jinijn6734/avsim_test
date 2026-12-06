from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


PROJECT = Path(__file__).resolve().parents[4]
ROUTE = "b0c9d2329ad1606b|2018-08-02--08-34-47"
SEGMENT = "40"
RAW = PROJECT / "datasets/public/driving/comma2k19/Example_1" / ROUTE / SEGMENT
OUTPUT = PROJECT / "datasets/prepared/driving/comma2k19/example_1_segment_40.npz"
FRAME_INDICES = np.arange(20, 140, 2)
FUTURE_HORIZON_S = 0.5
MAX_SAMPLE_GAP_S = 0.05


def timestamps(path):
    times = np.load(path, allow_pickle=False)
    if times.ndim != 1 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError(f"단조 증가하는 측정 시각이 필요합니다. {path}")
    return times


def read_stream(name, width):
    directory = RAW / "processed_log" / name
    times = timestamps(directory / "t")
    values = np.load(directory / "value", allow_pickle=False)
    if values.shape != (len(times), width) or not np.isfinite(values).all():
        raise ValueError(f"측정값의 크기 또는 유한성을 확인하세요. {directory}")
    return times, values


def latest_indices(times, anchors):
    indices = times.searchsorted(anchors, side="right") - 1
    if (indices < 0).any() or (anchors - times[indices] > MAX_SAMPLE_GAP_S).any():
        raise ValueError("프레임 이전 50 ms 이내의 센서값이 필요합니다.")
    return indices


def read_images():
    camera = cv2.VideoCapture(str(RAW / "video.hevc"))
    images = []
    try:
        for index in range(FRAME_INDICES[-1] + 1):
            if not camera.grab():
                raise ValueError(f"영상의 {index}번 프레임을 읽을 수 없습니다.")
            if index not in FRAME_INDICES:
                continue
            success, bgr = camera.retrieve()
            if not success or bgr.shape != (874, 1164, 3) or bgr.dtype != np.uint8:
                raise ValueError(f"예제 영상의 {index}번 BGR 프레임을 확인하세요.")
            images.append(cv2.resize(bgr, (582, 437), interpolation=cv2.INTER_AREA))
    finally:
        camera.release()
    return np.stack(images)


def main():
    frame_times = timestamps(RAW / "global_pose/frame_times")[FRAME_INDICES]
    speed_times, speed = read_stream("CAN/speed", 1)
    speed_indices = latest_indices(speed_times, frame_times)
    horizon_times = frame_times + FUTURE_HORIZON_S
    future_indices = speed_times.searchsorted(horizon_times, side="left")
    if (future_indices >= len(speed_times)).any():
        raise ValueError("보조 정답에 사용할 미래 차속 측정이 없습니다.")
    future_times = speed_times[future_indices]
    if (future_times - horizon_times > MAX_SAMPLE_GAP_S).any():
        raise ValueError("미래 차속 시각이 지정한 범위를 벗어났습니다.")

    count = len(frame_times)
    arrays = {
        "dataset": "comma2k19",
        "route_id": ROUTE,
        "segment_id": SEGMENT,
        "frame_index": FRAME_INDICES,
        "frame_time_s": frame_times,
        "image_bgr": read_images(),
        "speed_mps": speed[speed_indices, 0],
        "speed_time_s": speed_times[speed_indices],
        "sonar_valid": np.zeros((count, 4), dtype=bool),
        "previous_action_valid": np.zeros(count, dtype=bool),
        "avsim_action_valid": np.zeros(count, dtype=bool),
        "target_future_speed_mps": speed[future_indices, 0],
        "target_future_speed_time_s": future_times,
        "target_future_speed_valid": np.ones(count, dtype=bool),
    }
    for path, key, time_key, width in (
        ("CAN/wheel_speed", "wheel_speed_mps", "wheel_speed_time_s", 4),
        ("IMU/gyro", "gyro_frd_rad_s", "gyro_time_s", 3),
        ("IMU/accelerometer", "source_accelerometer_frd", "accelerometer_time_s", 3),
    ):
        times, values = read_stream(path, width)
        indices = latest_indices(times, frame_times)
        arrays[key] = values[indices]
        arrays[time_key] = times[indices]
    arrays["imu_angular_velocity"] = arrays["gyro_frd_rad_s"].astype(np.float32)
    arrays["imu_angular_velocity"][:, 1:] *= -1
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as staging:
        archive = Path(staging) / OUTPUT.name
        np.savez_compressed(archive, **arrays)
        archive.replace(OUTPUT)
    print(f"{count}개 프레임과 보조 정답을 저장했습니다. {OUTPUT}")


if __name__ == "__main__":
    main()
