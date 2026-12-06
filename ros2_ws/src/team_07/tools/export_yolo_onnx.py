import ast
import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/avsim-yolo-export-config")

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))
from team_07.settings import YOLO_MODEL_FILENAME

SOURCE = PACKAGE / "models" / "event_signal_5class.pt"
DESTINATION = PACKAGE / "models" / YOLO_MODEL_FILENAME
NAMES = dict(enumerate(("person", "car", "traffic_cone", "traffic_light", "school_zone_sign")))


def fingerprint(path):
    digest = hashlib.blake2b()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    import onnx
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    model = YOLO(str(SOURCE), task="detect")
    if model.names != NAMES:
        raise ValueError(f"5클래스 순서 불일치: {model.names}")
    print(f"source={SOURCE}\ncheckpoint_epoch_raw={model.ckpt.get('epoch')}\nnames={model.names}", flush=True)
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="avsim-export-", dir=DESTINATION.parent) as directory:
        model.model.pt_path = str(Path(directory) / DESTINATION.with_suffix(".pt").name)
        exported = Path(model.export(format="onnx", imgsz=640, batch=1, dynamic=False,
                                     quantize=32, opset=12, simplify=False, nms=None, device="cpu"))
        graph = onnx.load(str(exported))
        onnx.checker.check_model(graph)
        metadata = {entry.key: entry.value for entry in graph.metadata_props}
        if ast.literal_eval(metadata.get("names", "{}")) != NAMES:
            raise ValueError("ONNX names 불일치")
        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        tensor = session.get_inputs()[0]
        if tensor.shape != [1, 3, 640, 640] or tensor.type != "tensor(float)":
            raise ValueError(f"ONNX 입력 불일치: {tensor.shape} {tensor.type}")
        print(f"input={tensor.shape} {tensor.type}; output={session.get_outputs()[0].shape}", flush=True)
        exported.replace(DESTINATION)
    print(f"onnx={DESTINATION}\nsource_blake2b={fingerprint(SOURCE)}\nonnx_blake2b={fingerprint(DESTINATION)}")


if __name__ == "__main__":
    main()
