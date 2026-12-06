import csv
import os
import sys
from pathlib import Path
from time import perf_counter

os.environ['YOLO_CONFIG_DIR'] = '/tmp/avsim-yolo-export-config'
os.environ['YOLO_OFFLINE'] = 'true'
os.environ['YOLO_AUTOINSTALL'] = 'false'

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'ros2_ws/src/team_07'))
from team_07.image_preprocessing import letterbox_bgr

OUTPUT = Path(__file__).resolve().parent
DATA = Path('/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15')
SOURCE = Path('/mnt/c/Users/polra/Downloads/yolo26s-FT-v1-history/weights/best.pt')


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    model = YOLO(str(SOURCE), task='detect')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(ROOT / 'ros2_ws/src/team_07/models/event_signal_5class.onnx'), options,
                                   providers=['CPUExecutionProvider'])
    with (ROOT / 'artifacts/yolo_detection_test_20261130_0014/examples.csv').open() as stream:
        examples = {row['image']: row for row in csv.DictReader(stream)}
    (OUTPUT / 'frames').mkdir(exist_ok=True)
    metrics = []
    predictions = []
    for index, (path, row) in enumerate(examples.items()):
        canvas = cv2.imread(str(DATA / path))
        original = canvas[80:560].copy() if row['source'] == 'avsim_camera' else canvas
        frame_path = OUTPUT / 'frames' / f'{index:02d}.png'
        cv2.imwrite(str(frame_path), original)
        prepared, geo = letterbox_bgr(original)
        tensor = np.ascontiguousarray(prepared[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        before = perf_counter()
        raw = session.run(None, {'images': tensor})[0]
        onnx_ms = (perf_counter() - before) * 1000
        actual = non_max_suppression(torch.from_numpy(raw), conf_thres=.25, iou_thres=.7, max_det=300)[0].numpy().copy()
        actual[:, :4] = geo.restore_boxes(actual[:, :4])
        result = model.predict(prepared, imgsz=640, rect=False, quantize=32, device='cpu',
                               conf=.25, iou=.7, max_det=300, augment=False, verbose=False)[0]
        expected = result.boxes.data.numpy().copy()
        expected[:, :4] = geo.restore_boxes(expected[:, :4])
        remaining = list(range(len(actual)))
        coordinate_errors, score_errors = [], []
        for box in expected:
            candidates = [j for j in remaining if actual[j, 5] == box[5]]
            if not candidates:
                continue
            best = min(candidates, key=lambda j: np.max(np.abs(actual[j, :4] - box[:4])))
            error = float(np.max(np.abs(actual[best, :4] - box[:4])))
            if error > 1.0:
                continue
            remaining.remove(best)
            coordinate_errors.append(error)
            score_errors.append(float(abs(actual[best, 4] - box[4])))
        entry = dict(frame=index, source_image=path, width=original.shape[1], height=original.shape[0],
                     pytorch=len(expected), onnx=len(actual), matched=len(coordinate_errors),
                     max_box_error_px=max(coordinate_errors, default=0),
                     max_conf_error=max(score_errors, default=0),
                     pytorch_inference_ms=result.speed['inference'], onnx_inference_ms=onnx_ms)
        metrics.append(entry)
        print(entry, flush=True)
        for x1,y1,x2,y2,score,cls in actual:
            predictions.append(dict(frame=index,x1=x1,y1=y1,x2=x2,y2=y2,score=score,class_id=int(cls)))
        if len(expected) != len(actual) or len(coordinate_errors) != len(expected):
            raise ValueError(f'추가 누락/불일치: {entry}')
    for filename, rows in [('comparison.csv', metrics), ('onnx_predictions.csv', predictions)]:
        with (OUTPUT / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
