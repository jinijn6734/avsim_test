# 이벤트 판 자동 이미지 수집

현재 반복 수집은 [repeat_collect.launch.py](repeat_collect.launch.py)로 시작한다. [repeat_collection.py](repeat_collection.py)가 새 무작위 이벤트 판과 기존 [automatic_collect.launch.py](automatic_collect.launch.py)를 회차마다 실행한다. [automatic_pilot.py](automatic_pilot.py)의 촬영용 코스를 자동 추종하면서 m001 YOLO 결과와 원본 이미지를 약 1초마다 저장한다.

[상세 기술서](../../docs/autonomous-collection-technical/README.egm.md)에 전체 구성, 센서·좌표계, 위치 적분·차선 보정, Pure Pursuit 수식, 신호·장애물 상태, 1초 기록과 실제 주행 분석을 정리했다.

이 디렉터리의 기존 `reference_course.csv`와 촬영용 추종기를 재사용한다. 코스 좌표를 쓰는 **데이터 수집 전용 주행기**이며 팀 제출용 센서 주행 정책과 구분한다. 미션 위치·종류·배치 순서나 과거 공식 미션 계획을 주행 입력으로 읽지 않는다. 최종 `team_07/Driver`에 코스 좌표를 연결하지 않았다.

## 여러 판을 자동으로 반복 수집

기존 시뮬레이터와 `drive.launch.py`, `manual_collect.launch.py`, `teleop_keys`, 이전 수집 launch를 먼저 종료한다. 프로젝트 루트의 **터미널 하나**에서 실행한다. 별도로 `run-sim.sh`를 실행할 필요는 없다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch datasets/sim_targets/repeat_collect.launch.py
```

ROS 환경은 위 두 줄로 직접 준비하며 반복 코드는 같은 셸의 환경을 자식 프로세스에 전달한다. 추가 `.sh`나 빌드는 필요하지 않다. 시뮬레이터 창을 표시하는 기존 `scripts/run-sim.sh`를 호출하며 파일은 수정하지 않는다. 기본값은 Ctrl+C까지 계속 반복이다. 정해진 횟수만 실행하려면 [repeat_collection.py](repeat_collection.py)의 `COLLECTION_ROUNDS = 0`을 `10` 같은 양의 정수로 바꾼다. 실행할 때 인자를 입력할 필요는 없다.

각 회차는 세션 안에서 중복되지 않는 무작위 시드로 시작하며 이벤트를 켠다. 이전 판의 Unity와 수집 프로세스 그룹이 종료된 뒤 다음 판을 시작한다. ROS 브릿지 서비스가 실행 중이면 회차 시작 전에 정지시키고, 배포 `run-sim.sh`가 현재 환경으로 다시 준비하도록 한다. 새 판의 카메라를 실제로 수신한 다음 주행·검출·기록을 시작한다. 미션 배치는 차량 제어 입력으로 사용하지 않는다.

다음 경우 현재 판을 마치고 다음 판으로 넘어간다.

- 공식 결과의 `completed`, `timeout`, `quit`.
- 촬영 주행기의 `DONE`, `TIME_LIMIT`, `OFF_ROUTE`.
- **360초 동안 odom 위치 변화가 0.5 m에 도달하지 않은 `NO_MOTION`.**
- 회차 전체 경과가 1500초를 넘은 `ROUND_TIME_LIMIT`.

무이동 검사는 목표 속도 명령과 분리한다. 최초 odom 위치를 기준점으로 잡고 위치 변화가 0.5 m 이상이면 기준점과 마지막 이동 시각을 갱신한다. 360초 동안 그 조건을 한 번도 만족하지 못하면 정지 명령을 보내고 촬영 주행기를 종료한다. 작은 위치 흔들림은 이동으로 세지 않는다. odom 수신이 끊겨도 경과 시간 검사는 계속한다. 휠 오도메트리 기준이므로 바퀴 미끄러짐과 실제 지도 위치 차이는 구분해야 한다.

카메라 시작 실패, 차량 명령 발행자 충돌, 검출기·기록기 오류처럼 수집 실행 자체가 실패하면 오류를 남기고 반복을 중단한다. Ctrl+C도 현재 프로세스를 정리하고 전체 반복을 끝낸다. 기존에 사용자가 켜 둔 다른 Unity를 자동으로 종료하지 않으며 시작 단계에서 알린다.

저장 구조는 다음과 같다. 회차마다 새 기록기를 시작하므로 이미지 번호와 센서·검출 버퍼도 새로 시작한다.

```text
datasets/autonomous_yolo/batch_<시작 시각_KST>/
  batch.log
  rounds.csv
  round_000001_seed_<시드>/
    raw/
    annotated/
    collection.csv
    frames.csv
    detections.csv
    model.csv
    drive.csv
    drive.log
    session.log
    ros_logs/
    collector.log
    simulator.log
    scenario_result.json
  round_000002_seed_<다른 시드>/
    ...
```

`rounds.csv`는 회차·촬영 그룹 ID·시드·KST 시작/종료 시각·경과 시간·중단 원인·마지막 주행 상태·원본 수·오류를 기록한다. 공식 결과의 `completed`와 내부 `DONE`은 별도 열이다. 무이동으로 중단한 판은 내부 `NO_MOTION`이며, Unity를 끄면서 쓴 공식 결과는 `quit`일 수 있다. 완료·실패한 회차의 파일 모두 보존한다. `scenario_result.json`은 기존 시뮬레이터가 쓰는 공식 결과이며 새 설정 파일이 아니다.

같은 회차의 인접 영상은 같은 학습/검증/시험 분할에 넣는다. `group_id`와 시드를 분리 기준으로 쓸 수 있다. `raw/`가 학습 이미지 후보이며 YOLO 예측은 정답 라벨이 아니다. 자동 수집만으로 검수·라벨·분할·모델 학습이 실행되지는 않는다.

## 한 판만 수집

기존 `drive.launch.py`, `manual_collect.launch.py`, `teleop_keys`를 종료한다. 새 판 하나를 연 뒤 프로젝트 루트에서 터미널 두 개를 사용한다.

터미널 1 — 이벤트가 있는 새 시뮬레이션:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh
```

터미널 2 — 자동 운전·검출·1초 기록:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch datasets/sim_targets/automatic_collect.launch.py
```

수집 launch는 실행 중인 Linux AvSim이 하나인지 확인하고 `-scenarioOff` 판이면 시작을 거부한다. 이번 이벤트 수집에 `--no-scenario`를 사용하지 않는다. main/M2 차선 검출만 따로 개발할 때 적용하는 기존 무미션 원칙은 유지한다.

## 저장과 주행 동작

`datasets/autonomous_yolo/<시작 시각_KST>/`에 저장한다.

| 항목 | 내용 |
|---|---|
| `raw/` | 약 1초 간격의 원본 PNG |
| `annotated/` | 같은 프레임의 YOLO 상자·클래스·신뢰도 표시 |
| `frames.csv`, `detections.csv` | 영상 시각·수신 상태·클래스별 개수·객체 좌표 |
| `model.csv` | 실행 모델과 1초 간격 등 기록 설정 |
| `collection.csv` | 데이터 수집 목적, 이벤트 모드, 실제 시뮬레이터 실행 명령 |
| `drive.csv`, `drive.log` | 추정 코스 진행량, 속도·명령·전방 거리·신호·대기 이유 |
| `session.log`, `ros_logs/` | 기록기와 ROS 실행 로그 |

신호의 빨강·황색은 기존 카메라 판독으로 정지하고, 같은 신호의 초록을 두 번 확인하면 출발한다. 차선 표시가 없는 교차로에서는 촬영용 코스로 조향한다. 일반 구간 목표 속도는 3 m/s이며 곡선·신호·보호구역 판단으로 제한한다. 전방 센서가 3 m 이하이면 멈추고 3.5 m 이상으로 비워지면 출발한다. 정지 시간을 채웠다는 이유로 장애물을 통과하지 않는다. 영상·검출·odom·IMU·전방 센서가 최신 상태가 아니면 진행하지 않는다.

마지막 신호의 접근 구간에서 초록 상태로 정지선을 통과한 관측을 기억한다. 이때 관측한 정지선 위치 또는 촬영용 마지막 신호 기준점을 사용한다. 통과 뒤 우회전 중 보이는 측면 빨강으로 다시 신호 대기에 들어가지 않으며, 마지막 신호 통과 전의 빨강과 장애물·센서 정지는 유지한다. 도착 감속·정지 거리 조건은 바꾸지 않았다.

차량 명령 발행자는 촬영용 노드 하나다. 코스 끝이나 360초 무이동, 1,400초 제한, 경로 이탈·발행자 충돌 등으로 촬영 주행 프로세스가 끝나면 검출기와 기록기도 함께 종료된다. 검출기 또는 기록기가 먼저 종료되어도 나머지를 정리한다. Ctrl+C로 수집을 끝낼 수도 있다. 한 판용 launch에서는 다음 판을 직접 시작하며 여러 판을 자동으로 모을 때는 위 반복 launch를 사용한다.

한 판에는 8종 중 8개의 미션이 무작위로 배치되므로 모든 종류가 하나씩 나오지는 않는다. 새 무작위 판을 반복해 다양한 장면을 모으고, 같은 주행의 인접 프레임은 이후 같은 분할에 둔다. YOLO 예측은 정답 라벨이 아니며 학습에는 원본의 수동 검수·라벨이 필요하다. 이번 단계에서 학습은 실행하지 않는다.

## 확인한 범위

2026-12-02 반복 수집의 가상 프로세스 검사에서 `NO_MOTION` 판 이후 다른 시드의 다음 판 시작, 회차별 파일 보존, 공식 완료 여부 분리, Ctrl+C 정리와 시작 실패 시 중단을 확인했다. 주행 노드에서는 odom 위치 흔들림이 360초 제한을 갱신하지 않는 것과 0.5 m 이동 후 제한이 다시 계산되는 것을 확인했다. 새 Unity 판 여러 회차를 실제로 주행한 결과와는 구분한다.

빌드와 관련 검사 6개가 통과했다. 실제 문제 장면의 저장 영상·가상 센서에서 빨강 정지, 차선 공백의 초록 재출발, 장애물 대기·해제 후 출발, 센서 중단 정지와 단일 발행자를 확인했다. 이벤트 없는 판 거부와 1초 기록도 확인했다. 이 검사는 새 Unity 이벤트 판의 완주나 모든 이벤트 수집을 입증하지 않는다. [검사 기록](../../artifacts/automatic_collection_setup_20261130/README.egm.md)

이후 사용자 수집 판은 추정 진행량 2843.25 m까지 이동하고 원본 1033장을 기록했지만 마지막 교차로에서 측면 신호 재대기로 멈췄다. 해당 끝 구간만 수정했고 회귀 검사 3개가 통과했다. 수정 뒤의 새 판 완주는 아직 확인하지 않았다. [원인·수정·검사](../../docs/autonomous-collection-technical/README.egm.md#16-마지막-교차로-이후-재정지-문제와-수정)
