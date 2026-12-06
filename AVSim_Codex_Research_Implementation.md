# AVSim 주행 정책의 데이터 효율적 학습을 위한 영상·센서 시계열 정합

> 대상: 로컬 Ubuntu 환경의 Codex (프로젝트 설계 및 구현 위임 문서)  
> 작성일: 2026-11-24 | 버전: v0.1 | 과목: 비전시스템설계 (SRC3003)  
> 2026-11-25 연구 마무리. 수동 주행 기록기를 구현하고 공개 주행 표본에서 영상과 센서의 시간 정합을 확인했다. 모방학습·강화학습과 주행 성능 비교는 설계 단계까지 다뤘다. 과제 개발의 다음 우선순위는 main/M2의 OpenCV 차선 검출이다.
>
> 2026-11-26 진행 순서 정정. 팀 YOLO26s 학습 중에는 무미션 수동 시연 수집과 Stage B의 센서 시계열 입력 준비를 병행할 수 있다. 센서 인코더와 행동 출력의 입출력 형식도 독립적으로 확인할 수 있다. 현재 신호등 위치를 포함한 검출기는 7클래스이며, 점등색은 선택한 상자의 원본 영상에서 판독한다. Stage E의 영상 특징과 센서 이력 융합은 팀 YOLO 학습 완료 후 진행한다.
>
> 2026-11-30 후속 정리. 현재 다음 학습·평가 구성은 사람·차량·콘·신호기 몸체·보호구역 표지의 5클래스다. [YOLO 검출 문제 진단과 학습 완료 후 진행 계획](docs/yolo-detection-review-and-next-steps.md)에 관측 가능성, 카메라와 차량 좌표 정합, 저장 영상 비교, 실시간 판단과 Stage E의 연결 순서를 정리했다. 50 m·총 10픽셀은 설명용 예시이며 고정 기준이 아니다. 최종 미션과 정책에는 고정 코스·출발·도착 좌표나 좌표로 계산한 진행률을 입력하지 않는다는 최신 프로젝트 원칙을 적용한다.

## 0. Codex에 위임하는 목표와 작업 원칙

*Temporal Alignment of Vision and Sensor Data for Data-Efficient Driving Policy Learning in AVSim*

목표는 AVSim에서 **인간 수동 주행 1회 + 물리적으로 타당한 관측 증강 + 공개 주행 데이터**로 초기 정책을 학습하고, 시뮬레이터의 실제 행동 결과를 이용한 Online RL post-training으로 부족한 행동 경험을 보완하는 것이다. 최종 정책은 주행 중 인간의 조향/속도/자연어 명령 없이 동작해야 한다.

작업 원칙:
- 먼저 기존 프로젝트의 디렉터리, 실행 방식, ROS2 노드, 의존성, YOLO26s 체크포인트, 기록 가능한 토픽과 가이드를 조사한다. 현재 로컬 경로, 사용 GPU/VRAM, 설치 버전, 시뮬레이터 빌드 및 소스 접근 범위를 추측하지 않는다.
- 기존 YOLO 학습 코드·가중치·제출용 주행 패키지와 원본 과제 저장소를 보존한다. 별도 실험 디렉터리와 새 노드로 구현하고 변경 내역을 기록한다. 사용자가 허용하지 않은 외부 다운로드, 대형 공개 데이터셋 전체 다운로드, 평가 시스템 변경 및 장시간 학습은 자동 실행하지 않는다.
- 모델 규모, 데이터 포맷, RL 알고리즘의 초기값은 변경 가능한 config로 둔다. 아래 설계는 검증 가능한 기본값이지 최적화 결과가 아니다.
- 과제의 숨겨진 상태, 평가용 정답, 미션 배치나 seed별 정답을 실행 정책의 입력으로 넣지 않는다. Ground truth를 학습 보상에 사용하는 것은 과제 허용 범위를 먼저 확인한다. 접근 제한 우회나 시뮬레이터 바이너리 수정은 하지 않는다.
- 실제 실행·검증하지 않은 사항을 성공으로 기록하지 않는다. 각 단계에서 실행 명령, 버전, 데이터 수, 로그 경로, 오류, 테스트 결과, 남은 차단 요인을 `reports/`에 기록한다.
- **작업 순서:** 환경 조사 → 기록기 → 데이터 검증 → 증강 → 외부 데이터 어댑터 → 모방학습 → RL 환경 검증 → RL post-training → 독립 평가. 앞 단계의 통과 기준을 만족하지 못하면 다음 대규모 작업은 진행하지 않는다.

## 1. 연구 배경 및 결정 사항

### 1.1 현재까지 확인된 상태

- 기존 프로젝트에서 YOLO26s 사전학습 모델과 4-class fine-tuned 모델을 대상으로 공사 콘 예시 검출을 수행했다. 이전 프로젝트 보고상 `cones.jpg`에서 기존 모델 0개, 튜닝 모델 5개 검출(신뢰도 0.40~0.76)이었다. 기존 모델의 클래스 정의 및 입력 전처리가 달라 정량적 성능 향상의 통제 비교는 아니다. 로컬 가중치와 학습 결과를 다시 확인한다.
- 공개 주행 표본 60프레임에서 각 영상 시각까지 측정된 차속·IMU를 연결했다. 이 결과는 데이터 정합에 관한 것이며, 학습 정책의 AVSim 완주·양보 성능은 미측정이다. [변환한 표본](#실제-변환한-comma2k19-표본)
- 강의의 원래 시스템 철학은 영상 획득 → 인식 → 위치 해석 → 판단 → 로봇 행동이다. (이론 01 PDF p.12, p.14; `preview.pdf` p.15~17은 Unity 연동 참고 구조이며 실제 과제 인터페이스는 학생 가이드 우선.)

### 1.2 VLA에서 멀티모달 Driving Policy로 변경한 이유

VLA(Vision-Language-Action)는 이미지와 언어 목표를 조건으로 행동을 생성하는 정책이다. 사용자가 매 시점 조향/감속을 지시하면 자연어 기반 원격조작에 불과할 수 있지만, 최초의 목표만 주고 폐루프로 행동을 결정하는 VLA는 자율적으로 동작할 수 있다. 언어 모델이 반드시 필요하지는 않다.

본 연구에서는 주행 중 자연어 생성이 불필요하고 LLM의 연산량·지연을 피하려고 한다. SLM이라고 반드시 환각이 증가하는 것은 아니며, 언어 제거가 인식 오류나 위험한 정책 출력을 제거하지도 않는다. LLM/SLM 대신 Transformer의 attention을 이미지 특징과 수치 센서의 공간·시간 관계 학습에 사용한다.

- 채택: `Vision Encoder + Sensor Temporal Encoder + Multimodal Fusion + Action Head`.
- Vision: 기존 YOLO26s 특징 맵을 재사용하고 필요 시 detection head 병행.
- Language: 기본 설계에서는 제거. 경로 분기 해결을 위한 구조화된 route goal을 별도 입력할 수 있으나 실시간 인간 명령은 사용하지 않는다. 언어 조건을 다시 넣지 않는 한 통합 VLA로 부르지 않는다.
- Action: 초기 AVSim 전용 목표 속도 및 바퀴 조향각 예측. 장기적으로 ego-relative trajectory와 목표 속도 예측 및 경로 추종 제어기 비교.
- World Model(미래 환경 상태 예측)은 별도의 확장 연구이며 본 단계의 필수 요소가 아니다.
- Expert Agent 자동 수집, DAgger, DART식 실행 중 교정 시연은 초기 인간 주행 1회라는 가설을 유지하기 위해 기본 파이프라인에 넣지 않는다. 필요할 때 별도 실험군으로 승인 후 추가한다.

### 1.3 연구 질문 및 가설

| ID | 연구 가설 | 검증 방식 |
|---|---|---|
| H1 | 단일 시연 + 관측 증강으로 센서 및 영상 변화에 강한 초기 정책을 얻을 수 있다. | 동일 모델, clean/noise held-out 평가, 원본만 vs 증강 |
| H2 | 외부 주행 데이터의 공통 표현 사전학습이 AVSim의 부족한 행동 다양성을 보완한다. | 외부 데이터 유무 비교, AVSim fine-tuning 및 독립 seed 평가 |
| H3 | Online RL post-training이 새로운 환경에 대한 행동 경험을 제공하고 IL 대비 폐루프 성능을 개선한다. | 같은 IL checkpoint에서 시작, 동일 평가 seed, 동일 환경 budget 기록 |
| H4 (선택) | Sensor history와 attention 융합이 단순 MLP 및 현재 센서값만 사용하는 정책보다 유효하다. | backbone/입력/데이터 budget 통제한 ablation |

연구 성공은 가설을 입증하는 것뿐 아니라 실패 원인과 한계를 정량적으로 확인하는 것도 포함한다. 한 번의 시연으로 충분하다는 결론을 사전에 확정하지 않는다.

## 2. AVSim 환경 계약 (student guide 기준)

원본: <https://github.com/ingyu0808/avsim-assignment/blob/dce1397e8c440a872ac43d81fc4251b45db02315/docs/assignment/student-guide.md> (세션에서 열람한 commit). 로컬 `VERSION`, `README.md`, `docs/assignment/student-guide.md` 및 실행 스크립트의 실제 내용이 우선한다.

| Topic | Type | Nominal rate | 의미 |
|---|---|---:|---|
| `/camera/image_raw` | `sensor_msgs/Image` | 20 Hz | rgb8 640×480, 전방 영상 |
| `/camera/camera_info` | `sensor_msgs/CameraInfo` | 20 Hz | fx=fy=320, 수평 FOV 90° (가이드) |
| `/odom` | `nav_msgs/Odometry` | 30 Hz | 휠 기반 추정 위치/속도, GT 아님 |
| `/imu/data` | `sensor_msgs/Imu` | 100 Hz | quaternion, angular velocity, linear acceleration |
| `/ultrasonic/front` | `sensor_msgs/Range` | 20 Hz | 4 m 최대 거리 |
| `/ultrasonic/rear` | `sensor_msgs/Range` | 20 Hz | 동일 |
| `/ultrasonic/left` | `sensor_msgs/Range` | 20 Hz | 동일 |
| `/ultrasonic/right` | `sensor_msgs/Range` | 20 Hz | 동일 |
| `/cmd_ackermann` | `ackermann_msgs/AckermannDrive` | 약 20 Hz 권장 | `speed` m/s, `steering_angle` rad |
| `/reset_simulation` | `std_srvs/srv/Trigger` | service | 차량/판/odom 초기화 |

- 차량 길이 4.1 m, 폭 1.75 m, wheelbase 2.5 m. `base_link` 중심 기준 x 전방, y 좌측, z 위; 양의 조향은 좌측. 명령 조향 포화 약 ±0.61 rad. 목표 속도는 실제 속도가 아니며 시뮬레이터 자체 속도 상한이 없으므로 연구용 상한은 config 및 과제 안전 조건으로 제한한다. 초기 후진 금지(설계 제안).
- 명령이 0.5초 이상 끊기면 정지. 하나의 노드만 `/cmd_ackermann`을 발행하고 정책은 10 Hz부터 시험하되, 별도 명령 송신 루프는 약 20 Hz로 유지한다. 오래된 관측/정책 출력은 재사용하지 않고 watchdog이 정지시킨다.
- `speed=0`은 브레이크, 작은 양수 속도는 모터 감속으로 다르게 동작한다. 가이드 예: 평지 5 m/s에서 정지 약 2 m, 5→2.5 m/s 감속은 약 9 m. 초기 고속 학습보다 저속·안전한 진입을 우선한다.
- 초음파 4.0 m는 측정 범위 밖일 수 있고 미수신과도 구별해야 한다. 4 m만으로 먼 위험을 사전 판단할 수 없다.
- odom은 reset마다 원점; IMU yaw는 다른 절대 기준이며 중력 반작용 포함. quaternion 정규화, 축/단위/시간 기준 확인 후 fusion. 가이드상 IMU 자체 잡음은 없으나 증강은 별도 가설로 평가한다.
- Camera QoS `RELIABLE`, depth 1 권장. 기록용 QoS도 실제 publisher와 호환 여부를 검증한다.
- 코스 2,891 m, 제한 1,500 s, 신호 정지선 6곳. 경로는 동일하나 8개 미션 배치, 종류, 순서, 외형, 타이밍 등이 seed에 따라 달라진다. 도착 지점에서 정지해야 완주. 위치 암기나 이벤트 하드코딩 금지. 경로 안내/goal 입력이 과제상 허용되는 범위를 확인한다.
- 지원: `--seed`, `--no-scenario`, `--headless`, `--result`, reset, `grade.sh`. Headless도 GPU 필요. 공식 지원 OS는 Ubuntu 22.04/ROS2 Humble이며 WSL은 가이드상 미지원. 로컬 실제 환경 점검 후 진행.
- 미확인: 동기식 simulation `step`, 배속, pause, `/clock`, 실시간 collision/위반 GT, 여러 인스턴스 격리, 즉시 임의 위치 reset. 없는 기능을 있다고 가정하지 말 것.

### 2.1 미션별 행동 및 평가

| Mission | 요구 행동 |
|---|---|
| LateCrosser | 초록 신호라도 늦게 횡단하는 사람이 지나갈 때까지 대기 |
| Jaywalker | 무단횡단 보행자에게 정지 |
| UnsignalizedCrossing | 신호 없는 횡단보도에서 보행자 양보 |
| OccludedChild | 주차 차량 등 가림 위험에 선제 감속, 어린이 등장 시 정지 |
| CrosswalkWaiter | 건너지 않는 인도 보행자 때문에 불필요 정지하지 않음 |
| LeadVehicle | 끼어드는 차량의 속도 변화에 맞춰 추종·정지·재출발 |
| StoppedObstacle | 정차 차량/공사 콘 가까이에서 정지·대기; 조건 충족 시 제거 후 진행. 우회가 기본 정답이 아님 |
| SchoolZone | 시작~해제 표지 사이 10 km/h(2.78 m/s) 이하, 진입 전 감속 |

가이드상 장애물 제거 조건은 차량 기준점에서 막힌 지점까지 경로상 20 m 이내, 속도 0.15 m/s 미만에서 정지 후 5~15초 대기. 콘은 첫 콘에서 앞 범퍼 기준 약 10 m 안. 미션 위치·시간·위반 결과는 오프라인 진단용으로만 취급한다. 신호등 색상/위치는 별도 토픽 없음. 신호와 도로 영역의 시각 인식 검증 필요.

## 3. 권장 프로젝트 구조

기존 프로젝트를 조사한 뒤 아래 구조를 별도 하위 디렉터리에 배치하거나 현 구조에 매핑한다. 기존 파일을 무단 이동하지 않는다.

```text
avsim_research/
  README.md
  configs/{capture,data,model,il,rl,eval}.yaml
  src/
    capture/             # topic recorder, episode metadata, teleop adapter
    data/                # bag parser, aligner, schema, masks, splits, augmentation
    adapters/            # AVSim / external dataset
    models/              # YOLO adapter, sensor encoder, fusion, heads
    training/            # supervised IL, checkpoint, RL training
    env/                 # ROS2-Gymnasium wrapper, reward, action/safety adapter
    evaluation/          # official JSON parser, metrics, reports
  ros2_ws/               # 별도 노드 필요 시 기존 workspace에 안전하게 연결
  scripts/               # capture, preprocess, train, eval entrypoints
  tests/
  data/{raw,processed,splits,external}/
  runs/{il,rl,eval}/
  reports/{inventory,decisions,phase_status}/
```

- ROS2와 PyTorch 환경의 Python 버전 충돌을 확인한다. 필요 시 ROS 프로세스와 ML 프로세스를 분리하고 IPC를 명시한다. 임의로 시스템 ROS Python을 교체하지 않는다.
- Git 사용 여부 및 기존 관리 정책을 확인하고, 데이터·대형 checkpoint는 소스와 분리한다. 재현에 필요한 config, hash, dependency/version, 명령은 남긴다.

## 4. Stage A: Human Driving Recording (원본 시연 1회)

### A1. 환경 인벤토리 및 기록기 검증

```bash
# 기존 AVSim 저장소 루트에서 실행; 실제 위치/버전은 먼저 확인
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 topic list -t
ros2 topic info -v /camera/image_raw
ros2 topic hz /camera/image_raw
ros2 topic hz /odom
ros2 topic hz /imu/data
ros2 topic info -v /cmd_ackermann
ros2 service list -t
```

수동 시연용 기록기는 프로젝트 루트의 새 터미널에서 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run team_07 record_demo
```

- 기록기는 저장 경로를 표시하고 원본 토픽을 SQLite3 bag에 저장한다. 원본 영상만으로도 640×480×3×20×900 기준 약 16.6 GB/15분이 필요하다.
- 수동 조작이 Unity GUI 내부만으로 이뤄지면 `/cmd_ackermann`이 기록되지 않을 수 있다. ROS teleop adapter를 통해 실제 제어 명령과 타임스탬프가 기록되는지 먼저 점검한다. 타임스탬프/Action 기록이 안 되면 본 시연 시작 금지.
- 짧은 smoke run은 기록기 검증용이며 학습용 시연 횟수에 산입하지 않고 분리한다. 학습에 쓰는 인간 주행은 1회만 기본 가설로 유지한다.
- 2026-11-25 사용자 결정에 따라 본 시연 1회는 `./scripts/run-sim.sh --no-scenario`로 연 판에서 `teleop_keys`로 주행한다. 무작위 미션은 빠지고 고정 신호등은 남는다. 센서와 실제 발행한 명령은 한 rosbag에 보관한다. 리셋할 때는 기록을 끝내고 다음 판을 별도 bag으로 시작한다. 공식 결과와 주행 상태를 확인하고 실패 구간을 학습에서 구분한다. [수동 시연 기록 방법](ros2_ws/src/team_07/README.egm.md#수동-시연을-학습용으로-기록하기)
- 시연 순서와 명령 수신 시각은 오프라인 정렬에 사용한다. 주행 시점의 정책 입력은 현재까지 받은 센서와 이전에 실제로 보낸 명령이며, 출력은 새 목표 속도와 조향각이다. 초음파는 미션 유무와 관계없이 기록한다. 이 시연이 제공하는 행동 사례는 기본 주행과 신호 대응이며, 무작위 장애물에 대한 양보·정지는 별도로 평가한다.

### A2. 원본 episode metadata

최소 `episode_id`, `source`, `seed`, `sim_version`, `start/end`, `clock_domain`, `topic_types`, `topic_rates_measured`, `qos`, `image_encoding`, `teleop_version`, `result_path`, `completed`, `raw_hash`, `quality_flags`. 공식 JSON의 실제 스키마를 읽고 누락된 키는 null/unknown으로 보존한다. 단일 bag에 여러 reset을 섞지 않는다.

**통과 기준:** 이미지 디코딩 성공, 센서와 실제 ROS Action 기록 확인, 명령 발행 노드 1개, 시간 순서와 reset 경계 검증, 실제 수동 조작과 로그 일치, 공식 결과 및 metadata 확보. 실패 시 다음 단계 보류.

## 5. Stage B: 공통 데이터셋 및 동기화

### B1. 시간 정렬 규칙

현재 AVSim 리더는 운전 명령이 수신될 때 최신 관측 한 건과 그 시각보다 앞선 명령을 반환한다. 다음 구현은 같은 주행에서 0.1초 간격의 20개 시점 각각에 당시 수신한 odom·IMU·초음파·과거 명령, 측정 유효 여부와 경과 시간을 정렬하는 것이다. 현 리더의 샘플 20개를 그대로 이어 붙이면 명령 발행 주기에 따라 시간 길이가 달라진다. 짧은 기록으로 정렬을 먼저 확인하고, 사람이 무미션 판에서 주행한 원본 rosbag으로 학습용 입력과 행동 정답을 구성한다. [현재 샘플 리더](ros2_ws/src/team_07/team_07/demo_dataset.py)

- 카메라 20 Hz를 raw 보존; 초기 학습 anchor 10 Hz, 과거 관측 2초(20개 timestamp; 예: t-1.9,...,t). 센서 30/100/20 Hz는 causal resampling으로 맞춘다.
- 모든 원본 메시지의 `header.stamp`(있는 경우)와 bag 수신 시간을 보존. `AckermannDrive`는 header가 없으므로 bag/발행 시각 또는 기록용 stamped side channel로 명령 시점을 확보한다. `/clock` 지원 여부와 ROS time/wall/monotonic 기준을 조사하고 비교 가능한 시간축으로 변환한다.
- 입력은 예측 시각 이전에 사용 가능한 센서만 참조. 미래 센서의 선형보간으로 실시간 입력을 만들지 않는다. 최근 유효 관측 + age + mask를 사용. label은 결정/실행 시각과 관측 지연을 명시해 연결하고, 명령이 이미 적용된 결과를 같은 명령 예측의 입력에 혼입하지 않는다.
- 사람이 화면을 보고 명령할 때 반응 지연이 존재하므로 입력-명령 오프셋을 로그 및 학습 데이터에서 검토하고 설정으로 관리한다. reset, 누락, 불연속 구간을 가로지르는 window 금지.
- 센서 단위, frame, timestamp mismatch, NaN/Inf, quaternion norm, 이미지 누락, 초음파 saturation, 과도한 시간 gap을 검증. 허용 오차는 실측 분포 확인 후 문서화.

### B2. Schema (제안)

```text
observation:
  episode_id, source_id, timestamp_ns, frame_id
  image_ref, camera_intrinsics, image_age_ms
  sensor_history: float32[T, D]       # initial T=20, D는 feature spec에서 확정
  sensor_valid_mask: bool[T, D]       # missing != measured max range
  sensor_age_ms: float32[T, D]
  route_goal: optional               # 허용된 계획 입력만
label:
  action_cmd: float32[2]             # [speed_mps, steering_rad], AVSim only
  future_traj_ego: optional float32[H, 2]
  future_speed: optional float32[H]
  label_valid_mask
metadata:
  source_dataset, seed, event_tags, quality_flags, split, augmentation_parent
```

Feature 후보: odom forward speed/yaw rate, IMU angular velocity 및 acceleration xyz, 정규화된 orientation 표현, 4방향 초음파 및 saturation indicator, 과거에 실제로 발행한 action. 절대 map 위치/seed/평가 정보는 기본 policy input에서 제외한다. 위치나 route goal을 사용할 경우 경로 분기 해결 목적과 과제 허용 범위를 기록한다. 미래 궤적은 미래 pose를 현재 ego frame으로 변환한 label로만 사용하며 wheel odom 오차 및 drift를 검토한다.

### B3. 저장/분할/통계

- raw immutable rosbag + metadata + result. processed는 image 파일/압축 영상(정확한 frame index) + Parquet/NPZ 등 숫자 배열 + manifest; 실제 저장 형식은 I/O 벤치마크 후 선택.
- 원본 1회 시연 및 그 모든 증강 데이터는 동일한 train 그룹에 속한다. 단일 episode에서 독립적인 validation/test 주행을 만들 수 없다. IL 디버깅용 blocked holdout을 쓰면 경계에 history/horizon 이상의 gap을 두고 이를 독립 평가로 부르지 않는다.
- 공개 데이터는 원본 route/scene/episode 단위로 분리. AVSim train/RL seed, validation seed, final test seed를 고정하고 겹치지 않게 manifest 저장. test seed는 reward 튜닝에 사용하지 않는다. 코스 자체는 같으므로 unseen seed는 미학습 사건 배치 일반화이지 새로운 지도 일반화가 아니다.
- normalization 통계는 train의 유효값만으로 fit; masks는 보존. 파일 hash와 sample index를 기록. 일반 직진/정지 편중을 조사하고 event window 또는 steering/speed bin으로 학습 sampling을 조절한다. 평가 분포는 인위적으로 바꾸지 않는다.

**통과 기준:** raw↔processed 수량·시간·단위·좌표계 검증, causal alignment test, reset/window 경계 테스트, 원본/파생/seed 누수 테스트, 임의 샘플 overlay/센서-Action 타임라인 확인.

## 6. Stage C: Noise-based Augmentation

### C1. 핵심 원리 및 구현 방식

원본 관측에만 물리적으로 타당한 잡음을 넣되, 동일한 실제 상황을 표현하는 한 정답 행동은 유지한다. 증강된 관측은 새로운 독립 주행 경험이 아니다. 15분×10 Hz=9,000 anchor라는 가정에서 100배 증강은 900,000 관측 변형을 만들 뿐, 미션 수나 실제 상태 방문 횟수를 늘리지 않는다.

기본은 PyTorch Dataset/DataLoader의 **on-the-fly augmentation**. 모든 복제 영상을 디스크에 쓰지 않는다. 랜덤 seed, 분포/강도, modality mask, 원본 ID 및 augmentation recipe를 추적한다. clean sample을 일정 비율 유지(예: 초기 30%, 튜닝 대상). 원본 test는 untouched; 별도 corruption test만 평가 잡음 적용.

$$\tilde x_t = x_t + \epsilon_t,\quad \epsilon_t\sim\mathcal{N}(0,\sigma^2)$$

사용자가 제안한 2/3차 비선형 잡음의 후보(표준정규 $z$):

$$\epsilon_t=\alpha_1 z_t+\alpha_2(z_t^2-1)+\alpha_3 z_t^3$$

이는 Gaussian 난수의 다항 변환으로, 2차항은 중심화해 평균 0을 유지하고 3차항은 계수에 따라 꼬리 특성을 변경한다. 센서의 실제 비선형 전달 오차와 동일한 개념은 아니다. 항이 서로 독립이지 않으므로 분산은 $\alpha_1^2+2\alpha_2^2+15\alpha_3^2+6\alpha_1\alpha_3$ (표준정규 가정). 세 가지 잡음의 강건성을 비교할 때 RMS/분산 및 clipping 비율을 맞추거나 기록한다. 계수는 센서 단위/정상 범위 기준으로 설정한다. 실제 측정 오차라고 주장하지 않는다.

| Modality | 증강 후보 | 일관성 및 제한 |
|---|---|---|
| IMU | Gaussian, bias, drift, correlated/impulse, scale, polynomial | xyz 단위 유지, quaternion 별도 회전 perturbation 후 정규화, 중력 성분 고려 |
| Odom | speed/heading scale, drift, slip | pose와 twist를 관련된 오차 모델로 재적분; 실제 차량 운동 변경과 측정 오차 구분 |
| Ultrasonic | range-dependent noise, saturation, dropout, spike | 센서 유효 범위 준수, 4.0과 missing 구분 |
| Camera | Gaussian/Poisson 후보, gamma, exposure, contrast, blur, motion blur | RGB 범위, 색 신호의 의미, 가시성 유지; 강한 가림은 정책의 관측 가능성을 검토 |
| Time | causal delay, jitter, frame/dropout | 미래값 금지, missing mask/age 및 timestamp 일관성 |

- Bias/drift/gamma 등 느린 변화는 frame마다 독립 난수보다 episode/window 단위로 지속성 부여; 순간 white noise와 분리한다. 센서 간 관련 오차(예: slip)는 공동으로 샘플링한다.
- 각 강도는 raw 단위에서 설정하고 normalization 전에 적용. 처음에는 약/중/강의 bounded config를 구성하되 물리적/관측 범위 위반 비율을 검사한다. `alpha` 절대값, σ를 근거 없이 확정하지 않는다.
- 좌우 반전, 투시 변형, 실제 위치 교란은 기본 제외. 적용 시 steering sign, 좌우 센서, yaw rate, waypoint, route goal 및 교통 방향 모두 일관되게 변환해야 하며 우측통행 환경에서 부적합할 수 있다.
- 위험 신호·보행자 등 필수 증거가 사라질 정도의 증강에서 원래 진행 Action을 그대로 학습시키면 잘못된 감독 신호가 될 수 있다. 해당 sample 제거/보류 또는 명시적인 안전 목표로 별도 실험한다.
- RL replay에는 실제 transition을 저장한다. 관측 증강을 사용하더라도 상태 전이/보상/terminal을 임의로 생성하거나 Action을 바꾸고 다음 상태를 원래대로 두지 않는다.

**통과 기준:** seeded reproducibility, 분포/범위/clip 비율, temporal consistency, sensor mask 및 label 불변성 test, 원본/증강 시각·시계열 비교 report. clean baseline과 동일 split에서 비교 가능.

## 7. Stage D: Open Dataset Integration

### 2026-11-25 공개 데이터 선정 기준

첫째로 전방 RGB, 휠 기반 전진 속도·회전율, IMU 자세·각속도·가속도, 앞·뒤·왼쪽·오른쪽 초음파가 한 주행에 기록됐는지 확인한다. 둘째로 해당 시점에 실제 발행한 목표 속도(m/s)와 앞바퀴 조향각(rad)이 있는지 확인한다. 명령이 있으면 직전 명령은 입력, 현재 명령은 정답으로 나눌 수 있다. 차량에 센서가 장착돼 있어도 공개 파일에 채널이 들어 있어야 사용할 수 있다. [팀 학습 샘플](ros2_ws/src/team_07/team_07/demo_dataset.py) · [행동 규격](ros2_ws/src/team_07/team_07/policy_action.py)

| 확인한 공개 자료 | 배포된 관측·행동 | 이 연구에서 쓸 범위 |
|---|---|---|
| **Autoware 오류 사례, 2024-05-07 bag** | 배포 ZIP의 `metadata.yaml`에서 21.84초 동안 `camera0/image_rect_color` 163건, `imu_data` 158건, `localization/kinematic_state` 157건, 최종 `/control/command/control_cmd` 166건을 확인했다. 구형 Autoware 메시지의 `longitudinal.speed`는 목표 m/s, `lateral.steering_tire_angle`은 왼쪽 양수 rad다. | **관측과 두 행동 차원이 함께 있는 최우선 변환 후보**다. 차량 위치 추정 결과와 휠 오도메트리의 출처 차이, 원시 IMU 유효 성분, 4방향 초음파 결측을 구분한다. 공사 콘을 놓친 기록이므로 행동 모방에는 운전 품질을 확인한 구간만 검토한다. 메시지 수는 서로 정렬된 학습 표본 수가 아니다. [배포 ZIP](https://zenodo.org/records/14250642) · [사례 설명](https://zenodo.org/records/14209720) · [메시지 정의와 단위](https://tier4.github.io/autoware-documentation/tier4-main/how-to-guides/integrating-autoware/creating-vehicle-interface-package/creating-a-vehicle-interface-for-an-ackermann-kinematic-model/) |
| LEAD 123D | CARLA 주행의 전방 영상과 전문가가 그 순간에 계산한 `target_speed`(m/s)를 함께 제공한다. 데이터 설명은 `steer`를 rad로 쓰지만, 실제 기록 코드는 CARLA `VehicleControl.steer`의 정규화값을 저장한다. | 횡단·장애물 상황에서 **목표 속도 한 채널**을 학습할 우선 후보다. 조향 라벨은 AVSim 행동 손실에서 제외하고 시뮬레이터의 정답 위치·장애물 메타데이터는 정책 입력에서 제외한다. [공식 데이터 카드](https://huggingface.co/datasets/ln2697/lead-123d) · [필드 설명](https://github.com/kesai-labs/lead/blob/main/docs/data_access.md#speed--control) · [전문가 기록 코드](https://github.com/kesai-labs/lead/blob/main/src/lead/expert/expert_agent.py#L320) · [CARLA 명령 단위](https://carla.readthedocs.io/en/0.9.16/python_api/#carlavehiclecontrol) |
| AutoDRIVE Nigel | 영상 포함판은 카메라 2대, 바퀴 인코더, 자세·각속도·가속도, 속도·조향·스로틀을 제공한다. GitHub 경량판에는 영상이 없다. 공개 열에는 LiDAR가 있고 AVSim의 4방향 초음파는 없다. | 영상과 차량 운동을 함께 보는 후보. 1:14 차량의 실측 속도와 정규화 스로틀로 AVSim 목표 속도 정답을 만들지 않는다. [데이터 열과 실험 조건](https://github.com/Tinker-Twins/AutoDRIVE-Nigel-Dataset#dataset-structure) · [영상 포함 배포판](https://zenodo.org/records/7964080) |
| TUM RoboRacer-Dynamics / F1TENTH TinyLidarNet | TUM의 8자 주행 예제는 제어·IMU·odom·pose CSV 4개다. TinyLidarNet 수집 코드는 실제 `AckermannDriveStamped`와 `LaserScan`을 짝지어 저장한다. | 명령과 차량 반응을 대조하는 보조 자료다. 두 예제 모두 같은 시점의 전방 RGB를 제공하는 학습 샘플로 쓸 수는 없다. [TUM 예제 파일](https://github.com/TUM-AVS/RoboRacer-Dynamics/tree/main/data/Car1FiguresOf8) · [TUM 기록 토픽](https://github.com/TUM-AVS/RoboRacer-Dynamics/blob/main/DataAcquisition/DataAcquisitionREADME.md) · [TinyLidarNet 수집 코드](https://github.com/CSL-KU/TinyLidarNet/blob/main/data_collection.py) |
| comma2k19 | 전방 영상, 프레임 시각, CAN 실측 속도·바퀴별 속도, IMU 측정이 있다. 공개 예제는 한 주행의 1분 구간이다. | 작은 원본으로 관측 시각을 맞추고 영상·차량 운동 사전학습용 자료를 만드는 첫 변환 대상이다. 고속도로 통근 주행이므로 AVSim 보행자 양보 판단 평가는 별도로 한다. [저자 배포 형식](https://github.com/commaai/comma2k19#dataset-structure) · [공식 데이터 카드와 MIT 표시](https://huggingface.co/datasets/commaai/comma2k19) |
| nuScenes + CAN bus expansion | 전방 카메라에 CAN 확장의 장면별 IMU(100 Hz), 바퀴 회전수, 실측 차속, 조향 피드백을 대응할 수 있다. 기본 영상 자료와 CAN 확장은 별도 배포된다. | 실차 도시 주행에서 차체 운동과 미래 상대 궤적을 학습할 후보. 장면별 채널 가용성, IMU 축과 자세 기준을 확인한다. 조향 피드백을 앞바퀴 지령으로 쓰지 않는다. [공식 CAN 사전](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/can_bus/README.md) · [저자 변환 예시](https://www.nuscenes.org/tutorials/can_bus_tutorial.html) |
| Bench2Drive | 전방 RGB, IMU 가속도·각속도·나침반 방향, 속도계, CARLA `steer/throttle/brake` 기록이 있다. Mini 목록에는 보행자 횡단·공사 장애물 주행이 있다. | 무작위 이벤트가 없는 AVSim 시연을 보완하는 **장면·궤적** 후보. CARLA 조작값에는 AVSim과 같은 2값 명령 정답을 부여하지 않는다. 배포판을 정할 때 Hugging Face 데이터 카드(Apache-2.0)와 프로젝트 README(CC-BY-NC-ND)의 표기가 다른 점을 기록한다. [원본 수집 코드](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/tools/data_collect.py) · [Mini 주행 목록](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/docs/bench2drive_mini_10.json) · [데이터 카드](https://huggingface.co/datasets/rethinklab/Bench2Drive) · [프로젝트 이용 조건](https://github.com/Thinklab-SJTU/Bench2Drive/blob/0.0.4/README.md#license) |
| SEW Multimodal AMR | 동기화한 RGB와 실제 초음파 4개가 있다. 4개 모두 로봇 전면에 달려 있고 송수신 조합별 거리·반사 정보를 기록한다. | 근거리 반사체 인식용 후보. 이 4개 값을 AVSim의 전후좌우 4개 칸에 순서대로 넣으면 차량 뒤쪽을 측정한 것처럼 잘못 표시된다. [센서 배치](https://github.com/SEW-Eurodrive-Open-Source/Multimodal_AMR_dataset#ultrasonic-array) · [거리 메시지 형식](https://github.com/SEW-Eurodrive-Open-Source/Multimodal_AMR_dataset/blob/main/sensors_and_calibration/ultrasonic/ultrasonic.md) |

Autoware 5월 bag에서 직접 확인한 범위는 배포 메타데이터의 토픽·타입·수량이다. 이 주행을 변환할 때는 `camera0`의 장착 방향과 이미지 인코딩, 메시지 본문의 속도·조향 변화, 인식 실패 시점을 먼저 대조한다. 두 정답 차원을 모두 제공하는 출처라도 수동 전문가 시연과 자율 제어기의 실패 기록은 원본 주행 단위로 구분한다.

외부 자료는 각 영상 시각과 같거나 앞선 센서 측정으로 입력을 구성한다. 수신 시각이 없는 출처는 제공된 측정 시각을 기준으로 맞추고, 전송 지연은 미측정으로 남긴다. 연구안의 10 Hz·과거 2초 입력은 같은 주행 안에서 구성하고, 현재 AVSim 리더는 우선 한 시점의 관측을 반환한다. 축, 좌우 부호, 단위와 중력 포함 여부가 확인된 채널만 공통 입력에 연결한다. 누락된 초음파와 직전 명령은 마스크로 표시한다. 특히 4 m는 AVSim 센서가 실제로 범위 내 미검출을 보고한 값이다. 장면·원본 주행 단위로 분할하고 미래 실측 속도·상대 궤적은 보조 정답에만 사용한다. AVSim의 속도·조향 출력은 수동 시연의 실제 `/cmd_ackermann`으로 맞춘다.

카메라는 원본의 화각과 보정값을 보존하고, 모델 입력 크기로 바꿀 때 비율을 유지한다. LEAD의 RGB는 4 Hz이고 차량 상태는 20 Hz다. 10 Hz 입력을 구성할 때는 실제 영상 나이를 남기고, 동일 주행의 정상·변형 시점 영상은 같은 분할에 둔다. [공식 배포 주기와 분할 단위](https://huggingface.co/datasets/ln2697/lead-123d)

변환 자료에는 출처·주행 ID·단위·유효 마스크를 남긴다. AVSim 명령이 없는 표본에서는 행동 손실을 제외하고 보조 정답의 손실만 계산한다. 예를 들어 제동을 지시한 순간에도 차는 움직일 수 있으므로 실측 속도를 해당 시점의 목표 속도로 복사하면 제동 시점을 잘못 가르친다. 이후 외부 자료를 쓴 모델과 AVSim 시연만 쓴 모델을 동일한 미사용 시드의 완주·신호·양보 결과로 비교한다.

### 실제 변환한 comma2k19 표본

comma.ai의 `Example_1`에서 RAV4의 한 주행(2018-08-02, segment 40)에 속한 전방 영상, 프레임 시각, 실측 차속, 네 바퀴 속도, 가속도계, 자이로만 받았다. MIT 원문을 원본 옆에 보관했다. 전체 1분의 영상 시각 1,200개 중 원본 프레임 20부터 138까지 한 장씩 건너뛰어 약 10 Hz의 60행을 만들었다. 첫 프레임에서 마지막 프레임까지 5.90초다. 이 60행은 한 연속 구간에 속한다. [저자 원본과 버전](https://github.com/commaai/comma2k19/tree/4c7f1a6e1957745beadc1def0e7225f559b09a2a/Example_1) · [이용 조건](datasets/public/driving/comma2k19/LICENSE) · [변환 결과](datasets/prepared/driving/comma2k19/example_1_segment_40.npz)

| 변환 파일에서 읽을 값 | 의미와 용도 |
|---|---|
| `image_bgr` | 60 × 437 × 582 × 3, uint8. 1164 × 874 원본을 가로·세로 절반으로 줄여 화각을 보존했다. |
| `speed_mps`, `wheel_speed_mps` | 현재 실측 차속과 앞왼쪽·앞오른쪽·뒤왼쪽·뒤오른쪽 바퀴 속도(m/s). 이 구간의 현재 차속은 9.69~17.41 m/s다. |
| `imu_angular_velocity`, `source_accelerometer_frd` | 자이로는 원본의 전방·오른쪽·아래 축을 `[x, -y, -z]`로 바꾼 float32 rad/s다. 이는 장치 축의 방향을 맞춘 값이며 차량 장착각 보정은 별도로 필요하다. 가속도계는 장착 자세와 중력 처리의 일치를 확인하기 전까지 원본 축 값으로 보관한다. 오프라인 최적화로 얻은 자세는 입력에서 제외했다. |
| `sonar_valid`, `previous_action_valid`, `avsim_action_valid` | 모든 행에서 거짓이다. AVSim 초음파, 과거 Ackermann 명령, 현재 Ackermann 정답을 이 출처로 채우지 않는다. |
| `target_future_speed_mps` | 영상 시각에서 0.5초가 지난 뒤 처음 측정된 차속. 실제 시차는 0.500~0.522초였다. 영상·차량 운동 사전학습의 보조 정답이다. |

프레임·센서 시각은 장치 부팅 뒤의 초 단위다. 각 입력 센서의 직전 측정값을 원본과 대조했고, 선택한 표본에서 최대 시차는 CAN 14.37 ms, IMU 9.58 ms였다. `route_id`, `segment_id`, `frame_index`는 원본 추적·분할용이다. 설치된 시스템 Python으로 변환을 재현할 수 있다. [변환기](ros2_ws/src/team_07/tools/prepare_comma2k19_sample.py) · [comma2k19 데이터 논문](https://arxiv.org/abs/1812.05752)

```bash
/usr/bin/python3 ros2_ws/src/team_07/tools/prepare_comma2k19_sample.py
```

규모를 확대할 때는 주행별 채널 가용성, 좌표계와 보조 정답, 분할과 이용 조건을 확인한다. TransFuser는 센서 융합 설계를, nuPlan·Waymo는 궤적 사전학습을 검토할 추가 후보로 둔다.

## 8. Stage E: Base Architecture / Imitation Learning

```text
RGB frame -> YOLO26s backbone/neck -> pooled spatial tokens + 2D position
                                          |
Sensor history + masks + age -> temporal encoder + time embedding
                                          |
(optional route goal -> compact encoder) -> multimodal fusion -> shared latent
                                          |
                        AVSim Action Head [speed_cmd, steering_cmd]
                        (optional trajectory/speed auxiliary head)
                                          |
                      Safety/Action adapter -> /cmd_ackermann -> AVSim
```

- 기존 fine-tuned YOLO 체크포인트/클래스/입력 크기/정규화와 실제 feature layer를 조사. 고정된 layer index나 feature shape를 추측하지 말고 forward hook/공식 API로 검사하고 shape contract를 테스트한다. Image decoding RGB/BGR 중복 변환 방지.
- 초기 YOLO frozen; feature map을 `B×N_v×d`로 projection하고 spatial position 부여. 토큰 수를 pooling 또는 선택으로 제한. 최종 detection output만 쓰는 경량 baseline도 가능. 특징 추출 후 이미지 증강 효과가 사라지지 않도록 증강 이미지의 feature를 생성한다.
- Sensor encoder: `B×T×D` + validity/age → `B×T×d`, temporal position. masked attention 및 pooling. 처음 MLP baseline도 구현해 Transformer 필요성을 검증.
- Fusion: concat+MLP baseline vs cross-attention(예: sensor query, visual key/value) 또는 compact self-attention. Attention weight를 인과적 설명으로 단정하지 않는다.
- 시작 후보 `d=128`, 4 heads, 2 layers(128/256, 2~4 layers 탐색 가능). 10 Hz, 2초 history. 파라미터 수, GPU memory, 실제 inference latency 측정 후 조정. 모형 복잡도는 가설 검증의 수단이지 목적이 아니다.
- 출력은 우선 $a=[v^{cmd},\delta^{cmd}]$. 예측/정규화 및 물리적 clamp는 명시. 필요 시 trajectory auxiliary/공통 head; 최종 속도/조향 변환은 별도 controller. 교차로의 선택이 영상과 센서만으로 결정 불가능한 경우 goal-conditioned 구조를 검토(허용된 route information만).

### E1. Training

- 실험 A0: AVSim human raw only, Action BC. A1: A0 + noise. A2: external pretrain → AVSim raw BC. A3: external pretrain → AVSim augmented BC. 공유 모델·split·학습 budget 조건을 가능한 한 통제.
- Loss는 스케일 정규화된 속도/조향 Huber 또는 MSE + 선택적 trajectory/속도 auxiliary + smoothness. 원본 command speed를 실제 ego speed와 혼동 금지. 정지/회전 희소 label은 weighted sampling 검토. 모든 loss weight와 valid mask 기록.

$$L_{IL}=\lambda_v L_v+\lambda_\delta L_\delta+\lambda_p L_{traj}+\lambda_s L_{smooth}$$

Smoothness는 연속 시점 또는 예측 horizon 내에서만 계산하고 다른 episode를 연결하지 않는다. 필요한 급제동·회전을 억제하지 않는다. trajectory auxiliary의 GT는 오도메트리 오차 포함 여부를 명시. optional loss는 label이 없는 sample에서 mask.

- 작은 batch overfit test → 전체 pipeline smoke → 본 학습(승인 후). optimizer, scheduler, seed, epochs/steps, precision, checkpoint 및 source별 loss를 로그.
- validation open-loop action error만으로 완주 성능을 판단하지 않는다. 독립 validation seed에서 저속 폐루프 시험 후 RL 진입. 초기 정책이 움직이지 않거나 불안정하면 RL부터 강행하지 말고 원인을 분리한다.

**통과 기준:** finite loss/gradient, shape/mask/normalization 검증, 체크포인트 load 재현, 실제 추론 latency 확인, validation closed-loop에서 기본 주행 가능성과 실패 양상 확인. 절대적 성능 기준은 pilot 결과 후 확정.

## 9. Stage F: RL Environment와 Reward 설계 (필수 선행 feasibility gate)

### F1. Environment 계약

Gymnasium 호환 wrapper 후보: `reset(seed, options) -> (obs, info)`; `step(action) -> (obs, reward, terminated, truncated, info)`.

- AVSim의 동기식 step/pause API는 확인되지 않았다. 지원되지 않으면 real-time ROS wrapper로 일정 action period 동안 명령을 발행하고 다음 fresh observation을 수집한다. dt, action issue/apply time 추정, sensor age, stale/drop/timeout을 로그한다. 정확한 simulator tick을 보장하는 환경과 구분한다.
- reset 후 odom 원점, fresh sensor stamps, 실제 scenario seed, 차량 정지, 이전 queue/history 초기화를 검증한다. 같은 seed 실행 옵션과 reset service의 동작 차이를 확인한다. seed 변경이 reset에서 불가능하면 프로세스 재시작 사용.
- 정책 action 10 Hz 제안, 명령 송신 약 20 Hz, stale watchdog 및 speed/steering bounds. RL에서 실행한 최종 action과 제안 action을 둘 다 저장한다. safety override의 원인도 기록. 예측 실패·통신 단절 시 정지.
- 실제 termination(완주/허용된 실패 판정)과 timeout truncation을 구분. 시뮬레이터 종료/통신 오류는 환경 오류로 별도 표시하며 정답 성공/실패로 임의 처리하지 않는다.
- Reward에 사용할 정보 중 공식 JSON은 episode 종료 후 제공. 실시간 GT collision, traffic violation, lane progress, 정확한 obstacle positions 등을 임의로 가정하지 않는다. 접근 가능한 관측 기반 proxy와 실제 결과의 일치도부터 점검한다. 공식 평가 데이터 사용이 허용되지 않으면 오직 평가로 분리한다.
- 검증용 `random`/`zero`/`IL` policy 짧은 rollout으로 wrapper를 점검한다. 주행 실패가 시스템을 무한 대기시키지 않도록 timeout 관리. 다중 시뮬레이터 실행은 ROS_DOMAIN_ID, bridge, 결과 경로, 로그, 포트, GPU 격리를 실제 확인하기 전 금지.

**Gate F:** `reset/step`, fresh observation, 실제 Action 반영, reward sign/scale 및 reward availability, terminal/truncation, 공식 결과 기록 및 반복 재현 테스트가 통과해야 Online RL 학습 시작. 실시간 안전·진행 신호가 충분하지 않으면 RL을 보류하고 허용된 수집/모방학습을 개선하거나 별도 환경에서 사전 연구한다.

### F2. Cost / Reward

이론적 목표: $J(\pi)=\mathbb E[\sum_t\gamma^t r_t]$, $r_t=-C_t$.

```text
r_t = + w_progress * valid_forward_progress
      - w_collision * collision_event
      - w_yield * yield_violation
      - w_signal * signal_violation
      - w_lane * lane_departure
      - w_speed * school_zone_violation
      - w_idle * unjustified_idle
      - w_smooth * control_change
r_terminal += completion_bonus - terminal_violation_cost
```

이 식은 설계 목표다. 실제 실시간 측정이 가능한 항목만 구현하고, proxy/GT/terminal 항목별 source와 정확도를 `reward_spec.md`에 명시한다. 실시간 충돌 여부를 4 m 초음파만으로 확정하지 않는다. 같은 위반을 dense/terminal에서 중복 계산하지 않도록 한다. 진행도는 단순 누적 이동거리 대신 허용된 경로 진행 신호 사용; 이용 불가 시 proxy의 한계를 명시. 정당한 대기/양보는 idle penalty에서 제외할 근거 필요. Safety constraint는 reward penalty와 별도.

공식 결과 JSON에서 확인할 지표 후보: `completed`, `collision`, `yield`, `signal`, `speeding`, `unnecessary_stop`, `close`, 미션 목록 및 보행자 최소거리. 실제 JSON 구조를 조사 후 parser 작성. 학생 가이드상 보호구역 과속 판정은 3.0 m/s 초과가 1초 이상이나 실제 준수 목표는 2.78 m/s 이하. 평가 허용 오차를 주행 목표로 삼지 않는다.

Reward hacking 점검: 항상 정지, 고속 돌진, 미션 회피/되돌기, 정당한 정지 회피, 조향 과도 억제 등의 정책이 높은 reward를 얻지 않는지 단위 테스트 및 rollout 비교. 터미널-only reward는 credit assignment가 어려울 수 있다. 안전 제약 및 독립 평가를 유지한다.

## 10. Stage G: Online RL Post-training

### G1. 알고리즘 선택

- **우선 후보: bounded Residual PPO**. A3의 IL policy를 freeze하고, RL actor가 speed/steering 보정값을 출력. 초기 residual을 0에 가깝게 초기화하고 한계를 config로 설정. RL critic/value head와 stochastic action distribution을 명시. 학습의 log-prob는 실제 샘플링·squash 정의와 일치시킨다. shield 적용 전후 action 및 intervention을 기록하고 환경에서 실행하는 행동을 일관되게 다룬다.
- **대안: SAC** (연속 action, 실제 transition replay 재사용). Online 환경 비용이 지배적이면 비교. 초기 IL actor 이식과 critic 안정화, buffer 정책을 검토.
- **조건부 대안: AWAC** (offline-to-online). 신뢰할 수 있는 $(o_t,a_t,r_t,o_{t+1},done)$과 reward/terminal을 구성할 수 있을 때만 사용. 원본 시연의 reward 미확인 또는 관측 증강만 된 샘플은 그대로 RL transition으로 취급하지 않는다. AWAC와 PPO를 동시에 기본 구현하지 않는다.
- 첫 실험은 하나의 RL 알고리즘과 고정 encoder. 충분한 검증 뒤 backbone 일부 unfreeze, full actor fine-tuning 또는 imitation regularization 비교. 초기 정책 붕괴를 방지하기 위해 IL checkpoint와 성능 기준 유지.

$$a_t = \operatorname{Safety}\big(a_{IL}(o_t)+\operatorname{bounded}(\Delta a_{RL}(o_t))\big)$$

- 안전 supervisor는 조향/속도 bounds, 관측 stale/invalid, 가까운 장애물 등을 처리. 검증된 안전 시각 정보 부족 시 보수적 제한. 단순 clamp나 reward가 실제 안전을 보장하지 않는다. residual 한계가 정지 같은 필수 행동을 막지 않도록 독립 safety override 유지.
- Curriculum 후보: `--no-scenario`(신호등 존재)에서 기본 주행 안정화 → random scenario seed. 임의 미션 단독 spawn/부분 reset은 지원 확인된 경우에만. training seed에서 탐색하고 validation/test seed는 분리.
- 비용: 10 Hz에서 100k environment steps는 2.78시간, 1M은 27.78시간의 시뮬레이션 시간(실시간 1배·동작 유지 가정, 렌더링/학습/리셋 제외). 1회 15분 가정은 9k anchor. 먼저 1k~5k step pilot로 실제 steps/s, 종료/오류율, GPU 점유율, reward availability를 측정하고 본 budget을 결정한다. 시간 제한은 과제상 1500 s이며 장시간 실행을 무단 시작하지 않는다.

**통과 기준:** finite RL updates, 정상 reset/rollout, reward logging, safety intervention 기록, 동일 IL 시작점 대비 독립 validation seed에서 비교 가능한 결과. 실패 시 IL checkpoint 복원 및 원인 분석. RL 개선을 보장하지 않는다.

## 11. Stage H: 평가 및 Ablation

| ID | Human 1회 | Noise | External | Online RL | 목적 |
|---|:---:|:---:|:---:|:---:|---|
| A0 | O | X | X | X | 최소 시연 BC 기준 |
| A1 | O | O | X | X | noise 효과 |
| A2 | O | X | O | X | 공개 데이터 효과 |
| A3 | O | O | O | X | 결합 초기 정책 |
| A4 | O | O | O | O | A3 대비 RL 추가 효과 |
| A5 (선택) | O | O | O | O | MLP/Transformer 또는 residual/full 비교 |

별도 기존 YOLO+OpenCV+FSM/PID 주행 baseline이 있으면 참고군으로 평가하되 이 연구 가설을 위해 처음부터 완전 Expert를 개발하는 것을 강제하지 않는다. 각 조건의 데이터·optimizer steps·seed·RL interaction steps·elapsed time·parameter count를 명시한다. H1/A1 vs A0, H2/A2 vs A0 및 A3 vs A1, H3/A4 vs A3, H4/MLP vs attention.

- 평가: 동일한 held-out seed 집합의 paired evaluation. 각 run의 완주 여부, 주행시간, 충돌·양보·신호·과속·불필요 정지·근접 횟수, 미션별 대응 성공률(공식 로그로 구분 가능한 경우), 제어 변화량, inference latency p50/p95/p99, missed deadline, safety intervention, training cost. 공식 score는 실제 계산 정의를 확인해 별도 보고. 분모(episode/mission/km)를 항상 명시.
- 독립 corruption 평가: clean + 동일하게 고정된 약/중/강 noise 세트, 각 modality별/복합/dropout 조건. 증강 알고리즘과 동일한 경우만으로 일반화 주장 금지. 새 미션 배치와 강건성 평가를 분리.
- validation은 모델 선택용, final test는 결정 고정 후 1차 평가. 소수 seed pilot의 평균만으로 통계적 유의성을 주장하지 않는다. 충분한 paired seed에서 평균·중앙값·분산 또는 bootstrap CI(episode 단위) 보고.
- 동일 지도에서 seed만 변경하므로 다른 지도 또는 실제 차량으로의 일반화를 주장하지 않는다.
- 과제 가이드 기준 `grade.sh --launch "ros2 launch my_driver drive.launch.py" <seed...>` 사용 후보. 기존 스크립트 실제 옵션 확인, 제출 환경의 영상 처리 시각화 요구 유지, 평가 실행과 training wrapper를 분리한다.

## 12. 단계별 산출물과 첫 번째 실행 계획

| Phase | 핵심 산출물 | 진행 조건 |
|---|---|---|
| P0 | `reports/inventory.md`, interface/constraint 확인 | 로컬 상태 조사 |
| P1 | recorder + raw bag + metadata + smoke test | 센서/명령 capture 검증 |
| P2 | parser, schema, aligned dataset, QC report | 시연 1회 확보 |
| P3 | augment pipeline, parameter configs, consistency tests | P2 통과 |
| P4 | external adapter + subset manifest | 접근/라이선스/용량 확인 |
| P5 | A0~A3 checkpoint/log, IL eval | data contract 통과 |
| P6 | ROS-Gym wrapper, reward_spec, feasibility report | 실제 env 검증 |
| P7 | A4 RL checkpoint/log, rollback reference | P6 통과 및 budget 승인 |
| P8 | seed별 평가 JSON, ablation table, final report | 동일한 평가 protocol |

위 표는 연구 설계 당시의 단계별 계획이다. 2026-11-25에 이번 연구를 마무리했고, 이후 과제 작업은 미션을 끈 Unity 판에서 오른쪽 주행 차로의 양쪽 경계를 확인하는 단계로 이어진다. [main/M2 차로 유지](docs/2026-11-23_프로젝트_중간정리.md#mainm2-차로-유지와-진행주의-영역-1단계)

## 13. 연구 레퍼런스 (이번 세션에서 논의한 자료)

이 목록은 아키텍처 및 방법론 선정의 출발점이다. 실제 구현 전 원문과 버전/라이선스를 확인한다. 보고서에 성능 수치를 사용할 경우 원문 조건까지 검증한다.

- VLA 및 언어 기반 정책: [SayCan](https://arxiv.org/abs/2204.01691), [RT-2](https://proceedings.mlr.press/v229/zitkovich23a.html), [OpenVLA](https://openvla.github.io/), [π0](https://arxiv.org/abs/2410.24164), [LMDrive](https://openaccess.thecvf.com/content/CVPR2024/html/Shao_LMDrive_Closed-Loop_End-to-End_Driving_with_Large_Language_Models_CVPR_2024_paper.html), [DriveVLM](https://arxiv.org/abs/2402.12289). 기존 세션에서 Swin-Trajectory와 OpenDriveVLA도 후보로 논의했으나 상세 원문 재확인 후 채택한다.
- 멀티모달 센서 융합: [TransFuser](https://openaccess.thecvf.com/content/CVPR2021/html/Prakash_Multi-Modal_Fusion_Transformer_for_End-to-End_Autonomous_Driving_CVPR_2021_paper.html), [InterFuser](https://proceedings.mlr.press/v205/shao23a.html).
- 모방 및 증강: [DAgger](https://proceedings.mlr.press/v15/ross11a.html), [DART](https://proceedings.mlr.press/v78/laskey17a.html), [Domain Randomization](https://arxiv.org/abs/1703.06907), [ChauffeurNet](https://arxiv.org/abs/1812.03079).
- RL post-training: [Residual Reinforcement Learning](https://arxiv.org/abs/1812.03201), [AWAC](https://arxiv.org/abs/2006.09359), [PPO](https://arxiv.org/abs/1707.06347), [SAC](https://arxiv.org/abs/1801.01290). RLfOLD도 세션에서 관련 후보로 논의했으며 원문 재확인 후 참고.
- 과제 공식 가이드: 위 §2의 pinned link. ROS2 기록: [Humble rosbag2 tutorial](https://docs.ros.org/en/humble/Tutorials/Beginner-CLI-Tools/Recording-And-Playing-Back-Data/Recording-And-Playing-Back-Data.html).
- 강의자료: `비전시스템설계(이론)_01(컴퓨터비전과_비전시스템).pdf` p.12~14 (시스템·평가), `비전시스템설계(실습)_02(image_processing).pdf` p.15, p.26 (양자화·감마), `비전시스템설계(실습)_03(image_processing2).pdf` p.21~24 (잡음·필터), `preview.pdf` p.15~17 (Unity 구조 참고). 페이지는 PDF 물리 페이지 기준.
