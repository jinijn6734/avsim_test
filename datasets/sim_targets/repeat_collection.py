import csv
import json
import os
import secrets
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from av_sim_bringup.scenario_score import is_final, load_result

DATA = Path(__file__).resolve().parent
ROOT = DATA.parents[1]
OUTPUT_ROOT = ROOT / "datasets/autonomous_yolo"
COLLECTION_ROUNDS = 0
STARTUP_SECONDS = 90.0
ROUND_SECONDS = 1500.0
RESULT_WAIT_SECONDS = 5.0
SUMMARY_FIELDS = (
    "round", "group_id", "seed", "started_kst", "ended_kst", "elapsed_s", "stop_reason",
    "pilot_state", "estimated_s_m", "official_reason", "official_completed",
    "official_disqualified", "raw_images", "round_dir", "error",
)


def wall_time():
    return datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")


def log(batch, message):
    line = f"{wall_time()} {message}"
    print(line, flush=True)
    with (batch / "batch.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def ensure_no_simulator():
    probe = subprocess.run(["pgrep", "-x", "AvSim"], capture_output=True, text=True)
    if probe.returncode == 0:
        raise RuntimeError("실행 중인 AvSim을 먼저 종료하세요. 반복 수집이 새 이벤트 판을 직접 시작합니다.")
    if probe.returncode != 1:
        raise RuntimeError(f"AvSim 프로세스 확인 실패: {probe.stderr.strip()}")


def reset_bridge(stream):
    active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", "avsim-ros-bridge.service"], stdout=stream, stderr=subprocess.STDOUT)
    if active.returncode == 0:
        subprocess.run(["systemctl", "--user", "stop", "avsim-ros-bridge.service"], stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=30)


def read_result(path):
    try:
        result = load_result(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return result if is_final(result) else None


def last_drive(folder):
    last = {}
    path = folder / "drive.csv"
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("state") and row.get("estimated_s_m"):
                    last = row
    return last


def group_alive(process):
    process.poll()
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_group(process):
    if process is None:
        return
    for number, seconds in ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(process.pid, number)
        except ProcessLookupError:
            process.poll()
            return
        deadline = time.monotonic() + seconds
        while group_alive(process) and time.monotonic() < deadline:
            time.sleep(0.1)
        if not group_alive(process):
            return
    raise RuntimeError(f"수집 프로세스 그룹 종료 실패: {process.pid}")


def wait_for_camera(player):
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image

    context = Context()
    rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("avsim_collection_startup", context=context, enable_rosout=False)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)
    received = []
    node.create_subscription(Image, "/camera/image_raw", received.append, QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE))
    try:
        deadline = time.monotonic() + STARTUP_SECONDS
        while time.monotonic() < deadline:
            if player.poll() is not None:
                raise RuntimeError("카메라 준비 전에 시뮬레이터가 종료됐습니다. simulator.log를 확인하세요.")
            executor.spin_once(timeout_sec=0.2)
            if received:
                if node.count_publishers("/cmd_ackermann"):
                    raise RuntimeError("다른 차량 명령 발행자가 실행 중입니다. 기존 운전 노드를 종료하세요.")
                return
        raise RuntimeError(f"{STARTUP_SECONDS:.0f}초 안에 카메라를 수신하지 못했습니다. simulator.log를 확인하세요.")
    finally:
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()


def run_round(batch, number, seed, writer, summary):
    ensure_no_simulator()
    folder = batch / f"round_{number:06d}_seed_{seed}"
    folder.mkdir()
    result_path = folder / "scenario_result.json"
    row = dict.fromkeys(SUMMARY_FIELDS, "")
    row.update(round=number, group_id=f"{batch.name}/{folder.name}", seed=seed, started_kst=wall_time(), round_dir=folder.name, stop_reason="ERROR")
    started = time.monotonic()
    player = collector = None
    log(batch, f"회차 {number} 시작: seed={seed}; 저장={folder}")
    try:
        with (folder / "simulator.log").open("w", encoding="utf-8") as player_log, (folder / "collector.log").open("w", encoding="utf-8") as collector_log:
            reset_bridge(player_log)
            player = subprocess.Popen(
                [str(ROOT / "scripts/run-sim.sh"), "--seed", str(seed), "--result", str(result_path)],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=player_log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            wait_for_camera(player)
            collector = subprocess.Popen(
                ["ros2", "launch", str(DATA / "automatic_collect.launch.py"), f"output_dir:={folder}"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=collector_log, stderr=subprocess.STDOUT, start_new_session=True,
                env={**os.environ, "ROS_LOG_DIR": str(folder / "ros_logs")},
            )
            log(batch, f"회차 {number}: 카메라 수신, 자동 운전·YOLO·1초 이미지 수집 시작")
            next_report = time.monotonic() + 30.0
            while True:
                result = read_result(result_path)
                if result is not None:
                    row["stop_reason"] = "SIM_" + result["reason"].upper()
                    break
                if player.poll() is not None:
                    raise RuntimeError("공식 종료 결과 없이 시뮬레이터가 종료됐습니다. simulator.log를 확인하세요.")
                if collector.poll() is not None:
                    state = last_drive(folder).get("state", "COLLECTOR_EXIT")
                    row["stop_reason"] = state
                    if state not in ("DONE", "NO_MOTION", "TIME_LIMIT", "OFF_ROUTE"):
                        raise RuntimeError(f"수집 실행 오류: {state}. collector.log를 확인하세요.")
                    if state == "DONE":
                        deadline = time.monotonic() + RESULT_WAIT_SECONDS
                        while read_result(result_path) is None and player.poll() is None and time.monotonic() < deadline:
                            time.sleep(0.2)
                    break
                now = time.monotonic()
                if now - started >= ROUND_SECONDS:
                    row["stop_reason"] = "ROUND_TIME_LIMIT"
                    break
                if now >= next_report:
                    drive = last_drive(folder)
                    log(batch, f"회차 {number}: {drive.get('reason', '준비 중')}; 추정 {drive.get('estimated_s_m', '?')} m; 경과 {now - started:.0f}초")
                    next_report = now + 30.0
                time.sleep(0.2)
    except KeyboardInterrupt:
        row["stop_reason"] = "INTERRUPTED"
        raise
    except Exception as error:
        row["error"] = str(error)
        raise
    finally:
        cleanup_errors = []
        for process in (collector, player):
            try:
                stop_group(process)
            except RuntimeError as error:
                cleanup_errors.append(str(error))
        drive = last_drive(folder)
        result = read_result(result_path)
        row.update(
            ended_kst=wall_time(), elapsed_s=f"{time.monotonic() - started:.3f}",
            pilot_state=drive.get("state", ""), estimated_s_m=drive.get("estimated_s_m", ""),
            raw_images=sum(1 for _ in folder.glob("raw/*.png")),
        )
        if result is not None:
            row.update(official_reason=result.get("reason", ""), official_completed=result.get("completed", ""), official_disqualified=result.get("disqualified", ""))
            if result.get("seed") != seed:
                cleanup_errors.append(f"요청 seed={seed}, 공식 결과 seed={result.get('seed')}: 판 식별 불일치")
        if cleanup_errors:
            row["error"] = "; ".join(filter(None, (row["error"], *cleanup_errors)))
        writer.writerow(row)
        summary.flush()
        log(batch, f"회차 {number} 종료: {row['stop_reason']}; 원본 {row['raw_images']}장; 공식 completed={row['official_completed']}; {row['error']}")
        if cleanup_errors:
            raise RuntimeError(row["error"])
    return row


def collect_rounds(rounds=COLLECTION_ROUNDS, output_root=OUTPUT_ROOT):
    ensure_no_simulator()
    if rounds < 0:
        raise ValueError("COLLECTION_ROUNDS는 0 이상이어야 합니다")
    stamp = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d_%H%M%S_%f_KST")
    batch = output_root / f"batch_{stamp}"
    batch.mkdir(parents=True)
    log(batch, f"반복 데이터 수집: 회차 수={'Ctrl+C까지 계속' if rounds == 0 else rounds}; 출력={batch}")
    used_seeds = set()
    with (batch / "rounds.csv").open("x", newline="", encoding="utf-8") as summary:
        writer = csv.DictWriter(summary, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        summary.flush()
        number = 0
        while rounds == 0 or number < rounds:
            seed = secrets.randbelow(2_147_483_646) + 1
            while seed in used_seeds:
                seed = secrets.randbelow(2_147_483_646) + 1
            used_seeds.add(seed)
            number += 1
            run_round(batch, number, seed, writer, summary)
    log(batch, f"설정한 {rounds}회 수집 종료")
    return batch


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, interrupt)
    try:
        collect_rounds()
    except KeyboardInterrupt:
        print("반복 데이터 수집을 종료했습니다. 저장된 이미지와 CSV는 보존합니다.", flush=True)
        return 130
    except Exception as error:
        print(f"반복 수집 중단: {error}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
