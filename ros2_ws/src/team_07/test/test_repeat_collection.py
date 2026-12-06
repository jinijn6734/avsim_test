import csv
import importlib.util
import subprocess
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

PROJECT = Path(__file__).resolve().parents[4]
PLAYER_PROGRAM = """
import signal
import sys
import time
from pathlib import Path
folder = Path(sys.argv[1])
seed = int(sys.argv[2])
result = folder / 'scenario_result.json'
def finish(number, frame):
    if not result.exists():
        result.write_text('{"seed":%d,"reason":"quit","completed":false,"disqualified":false}' % seed)
    raise SystemExit(0)
signal.signal(signal.SIGINT, finish)
signal.signal(signal.SIGTERM, finish)
(folder / 'ready').touch()
while True:
    time.sleep(0.1)
"""
COLLECTOR_PROGRAM = """
import csv
import sys
import time
from pathlib import Path
folder = Path(sys.argv[1])
mode = sys.argv[2]
number = int(folder.name.split('_')[1])
seed = int(folder.name.split('_')[-1])
state = 'DRIVE' if mode == 'hang' else ('NO_MOTION' if number == 1 else 'DONE')
(folder / 'raw').mkdir()
(folder / 'raw/000001.png').write_bytes(b'synthetic_process_test_frame')
with (folder / 'drive.csv').open('w', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(('state', 'estimated_s_m', 'reason'))
    writer.writerow((state, 10 if number == 1 else 2890, state))
if state == 'DONE':
    (folder / 'scenario_result.json').write_text('{"seed":%d,"reason":"completed","completed":true,"disqualified":false}' % seed)
if mode == 'hang':
    while True:
        time.sleep(0.1)
"""


@pytest.fixture
def repeat_module(monkeypatch):
    path = PROJECT / "datasets/sim_targets/repeat_collection.py"
    spec = importlib.util.spec_from_file_location("repeat_collection_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ensure_no_simulator", lambda: None)
    monkeypatch.setattr(module, "reset_bridge", lambda stream: None)
    return module


def fake_runtime(module, monkeypatch, mode="normal"):
    original = subprocess.Popen
    players = []
    collectors = []

    def spawn(command, **kwargs):
        if Path(command[0]).name == "run-sim.sh":
            assert all(process.poll() is not None for process in players + collectors)
            folder = Path(command[command.index("--result") + 1]).parent
            seed = command[command.index("--seed") + 1]
            process = original(["/usr/bin/python3", "-u", "-c", PLAYER_PROGRAM, str(folder), seed], **kwargs)
            players.append(process)
            return process
        assert command[:2] == ["ros2", "launch"]
        folder = next(value.split(":=", 1)[1] for value in command if value.startswith("output_dir:="))
        process = original(["/usr/bin/python3", "-u", "-c", COLLECTOR_PROGRAM, folder, mode], **kwargs)
        collectors.append(process)
        return process

    def ready(player):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if list(Path(player.args[-2]).glob("ready")):
                return
            assert player.poll() is None
            time.sleep(0.02)
        raise RuntimeError("가상 시뮬레이터 준비 실패")

    monkeypatch.setattr(module.subprocess, "Popen", spawn)
    monkeypatch.setattr(module, "wait_for_camera", ready)
    return players, collectors


def test_no_motion_starts_a_new_seed_and_preserves_both_rounds(tmp_path, repeat_module, monkeypatch):
    module = repeat_module
    players, collectors = fake_runtime(module, monkeypatch)
    seeds = iter((100, 100, 200))
    monkeypatch.setattr(module.secrets, "randbelow", lambda limit: next(seeds))
    batch = module.collect_rounds(rounds=2, output_root=tmp_path)
    with (batch / "rounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert [row["seed"] for row in rows] == ["101", "201"]
    assert rows[0]["stop_reason"] == rows[0]["pilot_state"] == "NO_MOTION"
    assert rows[0]["official_completed"] == "False"
    assert rows[1]["official_completed"] == "True"
    assert rows[0]["group_id"] != rows[1]["group_id"]
    assert all(row["raw_images"] == "1" and not row["error"] for row in rows)
    assert all((batch / row["round_dir"] / "raw/000001.png").is_file() for row in rows)
    assert len(players) == len(collectors) == 2
    assert all(process.poll() is not None for process in players + collectors)


def test_interrupt_stops_both_process_groups_and_does_not_start_another_round(tmp_path, repeat_module, monkeypatch):
    module = repeat_module
    players, collectors = fake_runtime(module, monkeypatch, mode="hang")
    original = module.read_result
    interrupted = False

    def read(path):
        nonlocal interrupted
        if not interrupted and (path.parent / "drive.csv").is_file():
            interrupted = True
            raise KeyboardInterrupt
        return original(path)

    monkeypatch.setattr(module, "read_result", read)
    with pytest.raises(KeyboardInterrupt):
        module.collect_rounds(rounds=0, output_root=tmp_path)
    batch = next(tmp_path.iterdir())
    with (batch / "rounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["stop_reason"] == "INTERRUPTED"
    assert (batch / rows[0]["round_dir"] / "raw/000001.png").is_file()
    assert len(players) == len(collectors) == 1
    assert all(process.poll() is not None for process in players + collectors)


def test_camera_startup_failure_is_recorded_and_stops_the_batch(tmp_path, repeat_module, monkeypatch):
    module = repeat_module
    players, collectors = fake_runtime(module, monkeypatch)
    ready = module.wait_for_camera

    def fail(player):
        ready(player)
        raise RuntimeError("카메라 수신 실패")

    monkeypatch.setattr(module, "wait_for_camera", fail)
    with pytest.raises(RuntimeError, match="카메라 수신 실패"):
        module.collect_rounds(rounds=0, output_root=tmp_path)
    batch = next(tmp_path.iterdir())
    with (batch / "rounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1 and rows[0]["stop_reason"] == "ERROR"
    assert rows[0]["error"] == "카메라 수신 실패"
    assert len(players) == 1 and not collectors
    assert players[0].poll() is not None


def test_startup_wait_receives_a_new_camera_message(repeat_module, monkeypatch):
    import rclpy
    from rclpy.context import Context
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image

    monkeypatch.setenv("ROS_DOMAIN_ID", "48")
    monkeypatch.setattr(repeat_module, "STARTUP_SECONDS", 5.0)
    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("repeat_collection_camera_test", context=context, enable_rosout=False)
    publisher = node.create_publisher(Image, "/camera/image_raw", QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
    stopped = threading.Event()

    def send():
        while not stopped.is_set():
            publisher.publish(Image(height=1, width=1, step=3, encoding="rgb8", data=b"\0\0\0"))
            stopped.wait(0.05)

    sender = threading.Thread(target=send)
    sender.start()
    try:
        repeat_module.wait_for_camera(SimpleNamespace(poll=lambda: None))
    finally:
        stopped.set()
        sender.join()
        node.destroy_node()
        context.try_shutdown()
