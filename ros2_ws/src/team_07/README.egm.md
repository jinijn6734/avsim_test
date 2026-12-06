# team_07 구조와 실행 — EGM 문서

## System Overview

다른 세션에서 구현을 이어갈 때는 프로젝트 루트의 [추후진행사항.md](../../../추후진행사항.md)를 먼저 확인한다. 현재 다음 작업은 main/M2의 카메라 지역 경로 생성과 Pure Pursuit·곡률 기반 감속 연결이며, 해당 새 구조는 아직 구현하지 않았다.

ERICA 자율주행 과제의 팀 패키지다. 기본 주행은 현재 카메라 영상에서 검출한 차로 중앙으로 조향한다. 차선을 확인할 수 없으면 정지하고, 신호색·정지선·보호구역 판단으로 목표 속도를 제한한다. 갈림길 방향 선택과 도착 지점 인식은 구현할 과제다.

2026-11-27 결정에 따라 과거에 복원한 코스의 좌표는 데이터셋 제작에만 사용한다. 최종 미션과 학습 정책 추론에는 코스 좌표·출발점·도착점, 좌표로 산출한 진행률이나 정답 궤적을 입력하지 않는다. `/odom` 측정 간의 전진량은 영상에서 관측한 정지선까지의 거리와 보호구역 상태를 갱신할 때 사용한다.

시뮬레이터는 센서 데이터를 만들고 ROS 브릿지는 메시지를 전달한다. 팀 노드는 받은 값을 바탕으로 속도와 조향을 결정해 차량 명령을 보낸다.

2026-12-03에 구버전 v1.2의 지도·경로 생성·Pure Pursuit·속도·상태 관리와 현재 센서 주행을 대조했다. 경로 생성과 추종의 분리, 현재 영상에서 만드는 지역 경로, 차선 보정량의 조향 범위, 갈림길·도착의 남은 설계 항목을 [구버전 경로 역설계와 인사이트](../../../docs/legacy-route-analysis/README.egm.md)에 정리했다. 참고 원문은 실행하지 않는 텍스트 사본으로 보관했고 현재 주행 코드는 변경하지 않았다.

2026-11-30부터 기본 launch는 C++ `yolo_ros`와 Driver를 함께 실행한다. 사용자 5클래스 ONNX의 검출을 원본 영상 header와 맞춰 신호색·노면 판단에 전달하며, Python 실시간 중복 추론은 제거했다. 같은 날 다음 학습 train을 이미지 1,159장·클래스별 상자 622개로 연결했다. [설치·모델·검증·학습 경로](../../../docs/yolo-detection-review-and-next-steps.md#2026-11-30-ros-검출-연결과-균형-데이터-적용) · [외부 패키지 빌드](../third_party/README.egm.md)

## 이벤트 판 반복 데이터 수집 — 현재 방식

2026-12-02부터 한 판의 수집이 끝나면 새 무작위 이벤트 판을 시작하는 반복 실행을 추가했다. 기존 시뮬레이터와 운전·수집 노드를 종료하고 프로젝트 루트의 터미널 하나에서 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch datasets/sim_targets/repeat_collect.launch.py
```

기본값은 Ctrl+C까지 계속 반복이며 원본·검출 표시 이미지를 1초 간격으로 저장한다. **360초 동안 odom 위치가 0.5 m 이상 변하지 않으면 해당 판을 `NO_MOTION`으로 종료하고 다음 판을 시작한다.** 판마다 주행·검출·기록을 새로 시작하며 기존 파일은 보존한다. 일반 완주, 내부 도착, 시간 제한과 경로 이탈도 회차 종료 원인으로 남긴다. 수집 실행 자체의 오류는 기록 후 전체 반복을 중단한다.

결과는 `datasets/autonomous_yolo/batch_<시각_KST>/round_<회차>_seed_<시드>/`다. 상위 `rounds.csv`에서 이미지 수·중단 이유·공식 완료 여부를 확인한다. 횟수는 [반복 코드](../../../datasets/sim_targets/repeat_collection.py)의 `COLLECTION_ROUNDS`에서 정한다. `0`은 계속 반복, 양수는 지정 회차 수다. [저장 구조·실행·확인 범위](../../../datasets/sim_targets/README.egm.md#여러-판을-자동으로-반복-수집)

## 이벤트 판 한 번 자동 수집

시스템 구성과 사용 기술의 수식·구현·실제 주행 분석은 [상세 기술서](../../../docs/autonomous-collection-technical/README.egm.md)에 정리했다. 마지막 신호 통과 뒤 측면 빨강으로 재정지하는 조건만 보완했으며 기존 조향·속도·도착 거리 설정은 유지한다.

사용자의 최신 요청에 따라 수동 수집에서 자동 수집으로 전환하고 저장 간격을 **1초**로 바꿨다. 프로젝트 루트에서 기존 운전·수집 노드를 종료한 뒤 새 터미널 두 개를 사용한다.

터미널 1:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh
```

터미널 2:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch datasets/sim_targets/automatic_collect.launch.py
```

`--no-scenario` 판은 자동 수집 시작 단계에서 거부한다. 결과는 `datasets/autonomous_yolo/<시작 시각_KST>/`에 원본·검출 표시 PNG, 객체·프레임·주행 CSV와 로그로 저장한다. 일반 목표 속도는 3 m/s이며 신호·보호구역·곡선·전방 장애물 관측으로 제한한다.

이 실행은 기존 촬영용 코스 추종기를 재사용하는 **데이터 수집 전용 자동 운전**이다. 코스 자료는 팀 제출 패키지 밖에 두고, 최종 센서 주행 Driver에는 연결하지 않았다. 차선이 끊기는 교차로에서도 촬영용 코스로 진행하고, 빨강·황색 대기 후 초록 확인, 전방 장애물 대기 후 센서상 해제에 따라 출발한다. 미션 배치 정보는 입력으로 사용하지 않는다. [실행·제약·저장 파일](../../../datasets/sim_targets/README.egm.md) · [검사 근거](../../../artifacts/automatic_collection_setup_20261130/README.egm.md)

현재 확인은 저장 영상·가상 센서 기반이며 실제 이벤트 판의 완주와 모든 미션 촬영을 검증한 것은 아니다. 학습에는 원본에 정답 라벨을 확인해 붙여야 한다. 새 학습은 실행하지 않았다.

## 수동 운전으로 YOLO 데이터 수집

이 절은 이전 수동 수집 방법이며 계속 사용할 수 있다. 현재 자동 수집은 위 전용 실행을 사용한다. 현재 판의 저장 영상에서는 초록 신호 판독 뒤에도 차선이 유효하지 않아 정지가 유지되는 장면을 확인했으며, 해당 주행 제어 코드는 아직 수정하지 않았다.

기존 `drive.launch.py`가 실행 중이면 해당 터미널에서 Ctrl+C로 종료한 뒤 수집을 시작한다. 프로젝트 루트에 터미널 세 개를 열고 각각 다음 명령을 실행한다.

터미널 1 — 시뮬레이터와 ROS 브릿지:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh
```

터미널 2 — YOLO 검출과 1초 기록:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch team_07 manual_collect.launch.py
```

터미널 3 — 사용자의 키보드 운전:

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run team_07 teleop_keys
```

`w/s`는 속도 증가·감소이며 0 아래는 후진, `a/d`는 왼쪽·오른쪽 조향이다. Space는 정지와 조향 중앙, `q`는 키보드 운전 종료다. 키를 놓아도 직전 속도·조향을 유지하므로 정지하려면 Space를 누른다.

수집용 launch는 m001 검출기와 기록기만 시작하며 Driver·자동 리셋·차량 명령을 실행하지 않는다. `/cmd_ackermann` 발행은 `teleop_keys` 하나가 맡는다. 기본 객체 수집은 미션이 있는 판을 사용하고, main/M2 차선 전용 촬영은 기존 원칙대로 `--no-scenario` 판에서 진행한다.

결과는 `datasets/manual_yolo/<시작 시각_KST>/`에 쌓인다. `raw/`는 학습 자료 후보인 무손실 원본, `annotated/`는 같은 프레임의 검출 표시 이미지다. `frames.csv`, `detections.csv`, `model.csv`, `session.log`, `ros_logs/`도 함께 저장한다. 현재 공통 저장 간격은 1초이며 수신 상태 구분은 아래 기록기와 같다.

**YOLO가 그린 상자는 예측이며 정답 라벨이 아니다.** 학습에는 `raw/` 원본에 사람이 확인한 클래스·상자 정답을 붙여 사용한다. 이번 단계는 수집 준비까지이며 자동 라벨 확정·train/val/test 분할·학습은 실행하지 않았다. [수집 전용 실행 코드](launch/manual_collect.launch.py) · [검사 기록](../../../artifacts/manual_collection_setup_20261130/README.egm.md)

<a id="시뮬레이션-yolo-실-테스트와-5초-기록"></a>

## 시뮬레이션 YOLO 실 테스트와 1초 기록

아래는 기존 자율주행 스택의 실행 경로다. 현재 자동 수집에는 맨 위의 촬영 전용 실행을 사용하고, 수동 수집 시에는 `manual_collect.launch.py`와 `teleop_keys`를 사용한다.

2026-11-30 사용자 요청으로 `drive.launch.py`가 C++ 검출기·기존 Driver·`record_yolo`를 함께 시작하도록 구성했다. 실험 모델은 전체 비교의 m001, `20261129-044638-z752d3i2/weights/best.pt`와 동일한 팀 `models/event_signal_5class.pt`다. 실행에는 설치된 `event_signal_5class_m001.onnx`를 사용한다. 순위 1위는 상대 비교 결과이며 주행에 충분한 인식 성능을 확인했다는 의미가 아니다.

프로젝트 루트의 터미널 1에서 시뮬레이터를 시작한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh
```

프로젝트 루트의 터미널 2에서 다음 명령으로 모델 검출·기존 주행·기록을 함께 시작한다. Driver는 센서 확인과 리셋 후 차량 명령을 발행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch team_07 drive.launch.py
```

저장 위치는 `artifacts/yolo_sim_tests/<시작 시각_KST>/`이며 시작 로그에도 표시된다. 별도 모델 경로나 기록 간격 인자를 입력하지 않는다. 종료는 팀 실행 터미널에서 Ctrl+C다.

| 저장 항목 | 내용 |
|---|---|
| `raw/` | 약 1초마다 저장한 원본 카메라 PNG, 기본 640×480 |
| `annotated/` | 같은 시각의 검출 상자·클래스·신뢰도·수신 상태를 표시한 PNG |
| `frames.csv` | 샘플 시각, 원본·검출 stamp, 클래스별 개수, 결과 수신 상태, 이미지 경로 |
| `detections.csv` | 저장한 프레임의 객체별 클래스·신뢰도·원본 픽셀 좌표 |
| `model.csv` | 설치 모델 경로, 클래스, confidence 0.25, NMS IoU 0.7, 1초 간격 설정 |
| `session.log`, `ros_logs/` | 샘플링 상태와 ROS 노드 로그 |

원본과 결과의 stamp·frame_id가 일치하는 최근 프레임을 결합한다. 검출 결과 0개인 `received_empty`와 결과가 도착하지 않은 `missing`을 구분한다. 카메라 수신이 없거나 끊기면 `no_camera`·`camera_stale`을 기록하고 옛 영상을 새 사진으로 반복 저장하지 않는다. 저장 주기는 벽시계의 단조 증가 시간을 사용하고 원본 ROS 시각도 별도로 남긴다. 1초는 저장 간격이며 검출기는 계속 추론한다.

실시간 정답 라벨이 없어 F1·mAP를 자동 계산하지 않는다. 저장한 원본에 정답을 표시한 뒤 검출 CSV와 비교할 수 있다. 사용자 목표인 F1 90% 여부는 정답·신뢰도·IoU·평균 방식을 정한 평가에서 확인해야 한다. [기록 코드](team_07/record_yolo.py) · [모델·연결 검사와 저장 예시](../../../artifacts/yolo_sim_setup_20261130/README.egm.md)

이번 준비에서는 패키지를 빌드하고 저장 영상·가상 센서 검사 3개를 통과했다. 새 Unity 판의 실제 주행은 실행하지 않았다. main/M2 차선 조정은 기존 원칙대로 `./scripts/run-sim.sh --no-scenario` 판에서 진행한다.

## 과제 요구사항과 구현 선택

2026-11-18에 원본 [README](../../../README.md), [학생 안내서](../../../docs/assignment/student-guide.md), [배포 PDF](../../../docs/assignment/student-handout.pdf), [코스 그림](../../../docs/assignment/course-map.png)을 대조했다. PDF는 안내서와 다르면 안내서를 따르도록 명시한다. 다음 표는 현재 배포 문서의 요구사항이다.

| 구분 | 반드시 반영할 내용 | 근거 |
|---|---|---|
| 환경 | Ubuntu 22.04·ROS2 Humble·시스템 Python 3.10·NVIDIA GPU/드라이버. WSL은 공식 지원 대상이 아님 | 안내서 1절, PDF 1.1절 |
| 구현 범위 | 팀 패키지에서 카메라 영상 처리와 인식·판단·제어·launch를 직접 작성 | 안내서 서두·1절 |
| 카메라 | rgb8 640×480·20 Hz, RELIABLE·depth 1 구독 | 안내서 3절, PDF 2.1절 |
| 위치·방향 | odom은 출발점 원점의 휠 오도메트리이며 누적 오차가 있음. IMU 절대 자세와 좌표 기준이 다름 | 안내서 3절, PDF 2.2·2.3절 |
| 차량 명령 | `/cmd_ackermann`은 한 노드만 발행. speed는 m/s, steering_angle은 rad·양수 왼쪽. 0.5 s 넘게 끊기지 않게 계속 전송 | 안내서 3절 |
| 기본 주행 | 고정 코스 2,891 m를 오른쪽 차로로 주행. 종점 5 m 안에서 0.15 m/s 미만으로 정지. 제한 1,500 s는 판 생성부터 계산 | 안내서 4절, PDF 3절 |
| 신호 | 카메라로 신호를 찾고 색 판별. 정지선 6곳의 빨강·노랑에서 정지. 출발 직후 약 4 m 앞 첫 신호와 우회전도 포함 | 안내서 3·4절 |
| 이벤트 | 8종 중 8개 무작위 배치에 대응. 종류·위치·순서를 외워 판단하지 않음 | 안내서 5절 |
| 환경 조건 | 인도 보행자 24명 증가와 낮은 해가 각각 50% 확률. 인도 사람을 미션 보행자로 오인해 불필요하게 정지하지 않음 | 안내서 5절 |
| 화면 | 시뮬레이터와 함께 팀 영상 처리 창을 표시. 최종 인식 결과뿐 아니라 처리 과정도 보여야 함 | 안내서 2절, PDF 1.3절 |
| 주행 확인 | 충돌·양보·신호·과속·불필요 정지·근접·미완주 기준을 적용해 결과 확인 | 안내서 6절, PDF 5절 |

미션별로 늦게 건너는 사람·무단횡단·신호 없는 횡단보도·가려진 아이에는 정지·양보하고, 서 있기만 하는 사람은 불필요하게 기다리지 않는다. 끼어드는 차는 추종·정지·재출발하고, 정차 차량·공사 콘은 가까이에서 정지해 제거를 기다린다. 보호구역은 시작부터 해제까지 10 km/h 이하로 주행한다. 정차 차량·콘은 차량 기준점에서 막힌 지점까지 20 m 안에서 0.15 m/s 미만으로 정지해야 제거 대기가 시작되며 5~15 s 뒤 치워진다. 물체 검출만으로 이러한 행동 판단이 완성되지는 않는다.

[전처리 안내](../../../docs/image-preprocessing.md)와 [학습 안내](../../../docs/yolo-finetuning.md)는 팀의 구현·자료 준비 문서다. 640×640 letterbox, YOLO26s, 4클래스 또는 10클래스 후보, 파인튜닝 값은 교수자가 정한 필수 방식이 아니다. 일반 도로 `road`와 우리 진행 차로, 신호등 상자와 신호 색·정지선은 각각 구분해야 한다.

주석 금지, JSON dump 방식의 파라미터 설정 금지, 추가 실행 `.sh` 금지, 기본 `source` 후 launch, 사용자 직접 학습, `README.egm.md` 사용은 [사용자의 개발 원칙](../../../AGENTS.md)이다. 시뮬레이터 결과 형식과 이미 제공된 실행 스크립트는 과제 인터페이스다. 현행 배포 문서에서 확인하지 못한 이전 버전의 제출·배점 설명을 새 과제 지시로 단정하지 않는다.

## 기본 미션의 네 파트와 완주 기준

main/M2 차로 유지와 main/M3 신호 대응에서 먼저 확인할 대상은 **③ ROS 수신·판단과 ④ 차량 제어가 이루는 폐루프**다. 차량이 명령에 따라 움직이면 다음 카메라·odom·IMU 측정에 그 움직임이 나타나고, 팀 노드는 새 관측으로 다음 명령을 결정한다.

| 파트 | 현재 구현 | 통합 방향 |
|---|---|---|
| ① OpenCV | 진행 차로에서 차선·정지선·횡단보도·붉은 노면을 읽는다. 근거리 신호기 상자 안에서 점등색을 판독한다. | 차선 조향 보정, 정지선 거리, 신호 상태를 주행 판단에 제공한다. |
| ② YOLO | 카메라에서 차량 신호기 몸체와 지원되는 보호구역 표지의 상자를 찾는다. | 학습이 완료된 5클래스 가중치로 검출을 확인하고, 연구 단계에서 영상 특징을 정책 입력에 연결한다. |
| ③ 센서·카메라와 정책의 ROS Rx/Tx | 주행 노드가 카메라·odom·IMU·전방 초음파를 구독한다. 시연 기록을 읽는 코드에 시각 정합과 이전 명령 처리가 있다. | 실시간 판단 시각까지 수신한 영상·센서 이력과 직전 실제 발행 명령으로 정책이 새 목표 속도·조향각을 제안한다. ④가 적용한 최종 명령을 다음 판단의 이전 명령으로 쓴다. |
| ④ Drive | 현재 차로 경계에서 조향각을 계산하고, 커브·신호·보호구역에 따라 속도를 조절한다. `driver`의 0.05초 타이머가 `/cmd_ackermann`을 발행한다. | 한 노드가 최종 명령을 발행하고, 다음 센서 관측과 공식 주행 결과에서 차로 유지·정차·재출발·도착을 확인한다. |

실선은 현재 기본 주행 경로다. 점선은 연구안에서 VLA로 출발한 **영상·센서 기반 행동 정책**의 연결 계획이다. 현재 설계는 언어 입력 없이 학습한다. 평가 때는 그 시점까지 받은 관측과 이전에 발행한 명령으로 새 명령을 계산한다. [기본 주행](team_07/driver.py) · [시연의 관측 구성](team_07/demo_dataset.py) · [행동 출력 형식](team_07/policy_action.py) · [연구안 Stage E](../../../AVSim_Codex_Research_Implementation.md#8-stage-e-base-architecture--imitation-learning)

```mermaid
flowchart LR
    S[AVSim 차량과 센서] -->|ROS 브릿지| RX[③ 센서 수신]
    RX -->|카메라| CV[① OpenCV]
    RX -->|카메라| Y[② YOLO]
    Y -->|근거리 신호기 상자| CV
    Y -->|보호구역 표지| D[④ Drive]
    CV -->|차로 중앙·정지선·신호색·노면| D
    RX -->|odom 전진량·속도와 센서 수신 상태| D
    RX -. 영상·센서 이력 .-> P[③ 학습 정책]
    Y -. 영상 특징 .-> P
    P -. 목표 속도·조향각 .-> D
    D --> TX["/cmd_ackermann"]
    TX -->|ROS 브릿지| S
    TX -. 직전 발행 명령 .-> P
```

다음 확인은 새 무미션 판에서 수신 시각, 발행한 속도·조향각, 이후 odom·IMU와 차선 위치를 같은 구간에서 대조하는 것이다. 영상 추론을 포함해도 명령이 0.5초 넘게 끊기지 않는지 실제 발행 간격으로 확인한다. 이어 오른쪽 차로와 고정 신호의 정지·재출발을 지키며 2,891 m를 주행하고, 1,500초 안에 도착 지점 5 m 이내에서 0.15 m/s 미만으로 정지해 공식 결과의 `completed`가 참인지 확인한다. 근거리 신호색을 확인한 최근 촬영은 약 315 m에서 종료됐다. [과제 주행 조건](../../../docs/assignment/student-guide.md) · [최근 촬영 결과](../../../artifacts/main_m3/near_roi_holdout_20261127/result.json)

## Local Interface & Invariants

- [setup.py](setup.py)는 `driver`, `teleop_keys`, `record_frames`, `record_demo`, `record_yolo`를 ROS 실행 항목으로 등록한다. 두 ONNX 버전과 모델 설명을 설치하며 실행 파일 선택은 `settings.py`를 따른다.
- 설치 데이터에는 패키지 메타데이터, launch, 신호등 위치 검출 가중치와 모델 안내가 포함된다. [설치 목록](setup.py)
- [setup.cfg](setup.cfg)는 실행 파일 설치 경로를 `lib/team_07`로 둔다. [package.xml](package.xml)은 ROS·launch·메시지·OpenCV·NumPy 의존성과 pytest 테스트 의존성을 선언한다.
- [requirements.txt](requirements.txt)는 YOLO 도구용 추가 패키지의 버전을 기록한다. 이 파일의 설치는 `setup.py`가 자동으로 수행하지 않는다.

## Subdirectories & System Boundaries

| 폴더 | 역할과 경계 |
|---|---|
| [team_07](team_07/README.egm.md) | `Driver`, `CampusRoute`, 속도 제어와 공통 이미지·라벨 변환 |
| [launch](launch/README.egm.md) | `drive.launch.py` 하나로 C++ 검출기·Driver·1초 기록기와 내부 설정 실행 |
| [tools](tools/README.egm.md) | 데이터 준비·전처리·사용자 학습·docs 추론. 현재 ROS launch에서 호출하지 않음 |
| [test](test) | 기존 동작별 테스트. 문서 작성 때문에 실행하지 않음 |
| [models](models) | 기존 사전학습 검출·자세 가중치. 학습 결과 가중치는 프로젝트 루트의 `training_results`에 있음 |
| [detection_results](detection_results) | 오프라인 예시 추론의 그림과 기록. 실제 주행 결과와 구분 |

## Global Invariants

- 기본 launch에서는 `driver`가, 수동 주행에서는 `teleop_keys`가 각각 단독으로 `/cmd_ackermann`을 발행한다. 속도는 m/s, 조향은 rad이며 양수가 왼쪽이다.
- 임시 노드 이름 `team_07_driver`, 기본 domain 7, 순항 5.0 m/s는 `team_07/settings.py`에서 관리한다. 환경의 domain이 있으면 우선한다. 현재 `Driver.decide()`는 카메라 차선 조향과 신호·보호구역 속도 제한을 결합한다.
- 이미지·라벨 전처리는 동일한 좌표 변환을 사용한다. YOLO용 처리 영상은 BGR `uint8`이며 입력 정규화를 미리 중복 수행하지 않는다.
- 준비 도구 전체가 저장 용량 한도를 자동 보장하는 것은 아니다. [도구별 제한](tools/README.egm.md)을 확인한다. 프로젝트 운영 한도는 원본·결과·모델·가상환경을 포함한 20,000,000,000 bytes다.
- 사용자는 모델 학습을 직접 실행한다. 시뮬레이터·채점 규칙은 [학생 안내서](../../../docs/assignment/student-guide.md)를 기준으로 하고, 팀 코드의 정지 조건과 구분한다.

## Global Side Effects

- 주행 노드는 출발 과정에서 시뮬레이터 리셋을 요청하며 타이머로 차량 명령을 보낸다.
- 데이터·학습·추론 도구는 파일을 쓰고 일부는 기존 결과를 덮어쓰거나 GPU를 사용한다. 기본 주행 launch가 이 도구들을 실행하지는 않는다.

## System Verification

main/M3에서 YOLO 한 번으로 신호기 몸체와 어린이보호구역 표지의 위치를 찾는다. OpenCV는 선택된 신호기 내부의 점등색을 읽고, 같은 프레임에서 차선 검출이 정한 진행 차로 ROI로 붉은 노면과 횡단보도의 반복 흰 도색을 판독한다. 횡단보도와 단일 정지선은 따로 판단한다. 신호색이 불분명하면 `/team/traffic_state`에 `unknown`을 발행한다. [위치·색 판독](models/README.egm.md) · [5클래스 데이터](../../../datasets/preprocessed/event_detection_5class_school_zone_sign_80_5_15/README.egm.md)

보호구역 표지를 본 다음 30 m 안에서 진행 차로의 붉은 노면을 확인하면 목표 속도를 10 km/h로 제한한다. 표지가 사라져도 구역 상태를 유지하며, 유효한 차로에서 일반 노면이 연속 4 m 확인되면 해제한다. 차선 근거가 끊기거나 횡단보도 도색이 보이면 해제 거리를 다시 센다. 30 m와 4 m는 팀의 영상 관측 안정화 값이다. 신호 정지와 구간 감속이 겹치면 더 낮은 목표 속도가 적용된다. [구역 상태와 속도 제한](team_07/control.py) · [노면 판독](team_07/road_vision.py)

2026-11-26에 미션 없는 두 주행에서 저장한 전방 영상 59장과 47장으로 정지선 검출을 확인했다. 차 앞을 가로지르는 흰 도색의 폭과 도색 앞뒤의 밝기 차이를 검사한다. 59장 주행의 두 번째 신호 접근 29~35번에서는 7장 연속으로 정지선을 잡았고, 앞 범퍼까지의 영상 추정 거리는 12.14 m에서 0.78 m로 줄었다. 다른 주행의 39번 중앙분리섬에서는 정지선 후보가 없었다. 팀 7클래스 YOLO 학습이 끝나면 완료된 가중치를 적용하고, 미션 없는 판에서 세 번째 신호에 오른쪽 차로로 접근하며 신호 판독·제동 명령·실제 정차 위치를 대조한다. [검출 코드](team_07/road_vision.py) · [두 번째 신호 접근 원본](../../../datasets/sim_frames/20261125_114959_206682/000033.png) · [중앙분리섬 원본](../../../datasets/sim_frames/20261125_114035_172492/000039.png)

공식 기준 환경은 Ubuntu 22.04·ROS2 Humble·시스템 Python 3.10·NVIDIA GPU다. ROS 의존성은 `package.xml`, 추가 Python 의존성은 `requirements.txt`를 따른다.

2026-11-23에 데스크톱 PC의 Ubuntu 22.04 WSL2로 옮겼다. ROS 2 Humble과 팀 노드는 시스템 Python 3.10.12(`/usr/bin/python3`)를 사용한다. PC에서는 기본 Fast DDS를 사용하며 새 WSL 터미널은 기존 domain 값이 없을 때 7을 쓴다. 설정 전에 열어 둔 대화형 터미널은 `source ~/.bashrc`로 반영한다.

### 현재 main/M2 차선 검출 실행

프로젝트 루트에서 새 터미널 두 개를 연다. M2에서는 무작위 미션을 끄고 도로 표시와 고정 신호가 있는 상태에서 OpenCV 검출 결과를 확인한다.

**터미널 1 — 미션 없는 Unity**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh --no-scenario
```

**터미널 2 — 팀 주행과 영상 처리 창**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch team_07 drive.launch.py
```

청록색 경계가 오른쪽 차로의 양쪽 표시를 따르는지 직선·곡선에서 확인한다. 두 경계를 찾지 못한 장면에서는 진행 영역이 사라지고 `lane unknown`이 표시돼야 한다. 이 확인을 마친 뒤 이벤트를 통합할 때는 아래 절차로 **새 판**을 연다. [학생 안내서의 시작 옵션](../../../docs/assignment/student-guide.md#시뮬레이터-옵션)

### 기준 실행 (baseline)

기준 실행은 [학생 안내서 2절](../../../docs/assignment/student-guide.md#2-실행)을 따른다. 프로젝트 루트에서 새 WSL 터미널 두 개를 연다. 각 터미널에서 실행할 ROS 명령 전에 ROS 2 Humble과 워크스페이스 환경을 같은 셸에서 차례로 불러온다. 두 `source` 명령은 별도 줄에서 실행한다.

**터미널 1 — 시뮬레이터**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh
```

Unity가 새 무작위 판을 시작하고 ROS 브릿지가 자동으로 뜬다.

**터미널 2 — 자율주행 노드**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch team_07 drive.launch.py
```

`team_07`은 안내서 예시의 `my_driver`에 해당한다. Unity 창과 함께 팀의 영상 처리 창이 뜬다.

처음 설치한 환경에서는 Unity 창이 뜬 뒤, 환경을 불러온 터미널 2에서 `ros2 topic list`로 안내서 3절의 토픽을 확인하고 `ros2 topic hz /camera/image_raw`로 수신률이 20 Hz 안팎인지 확인한다. 이후 variation은 위 기본 실행에서 출발한다. 새 장비의 설치 절차는 [학생 안내서 1절](../../../docs/assignment/student-guide.md#1-준비)을 따른다.

### 검출 대상에 자동 접근해 촬영하기

기존 판의 결과에 기록된 시드와 미션 배치를 이용한다. 프로젝트 루트에서 환경을 불러온 뒤 수집 도구를 실행하면 같은 시드의 Unity와 촬영용 주행기가 시작된다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
/usr/bin/python3 ros2_ws/src/team_07/tools/collect_target_frames.py
```

기본 입력은 시드 1035142716의 공식 결과 파일이다. 다른 판을 재현할 때는 해당 판의 결과 파일 경로를 명령 끝에 붙인다. `--list`는 시뮬레이터를 띄우지 않고 촬영 후보를 출력한다. 복원한 184개 경로점과 출발·도착 위치는 촬영용 데이터 디렉터리에 보관한다. 이 자료로 자동 접근해 촬영한 기록은 데이터 수집 주행으로 분류한다. [촬영용 좌표](../../../datasets/sim_targets/reference_course.csv) · [판 배치](../../../datasets/sim_targets/plans/seed_1035142716.json)

수집 도구는 v2.1의 경로 자료에서 고정 신호 6곳의 정지선을, 공식 결과에서 무작위 미션의 경로상 위치를 읽는다. 어린이보호구역은 시작과 끝을 각각 계산한다. 차가 해당 지점에 도달하기 **25 m, 12 m, 6 m 전**을 촬영 후보로 잡는다. 거리는 경로를 따라 잰 값이다. 출발점보다 앞서 잡힌 후보는 출발점 한 곳으로 합치며 같은 정지선의 보행자와 신호등은 한 프레임에 대응한다.

결과는 `datasets/sim_targets/seed_<시드>/<촬영 시작 시각>/`에 저장된다. `points.csv`에는 배치 기준점과 촬영 후보의 지도 좌표(E 동쪽, N 북쪽, m), 주행 방향(북쪽 기준 시계 방향, °)이 있다. 예를 들어 `003_0039.0m.png`는 좌표표 3번 부근에서 차량의 추정 주행 거리가 39.0 m일 때 받은 640×480 전방 카메라 원본이다. 같은 지점에서 대기하는 동안에는 한 장만 저장한다. 마칠 때 Unity가 출력한 `scenario_result.json`의 배치를 입력 판과 대조한다.

미션 좌표는 장면을 찾을 기준점이다. 보행자는 움직이고 콘은 여러 개가 펼쳐지므로, 실제 사진을 열어 보이는 물체에 상자와 클래스 라벨을 붙인다. [수집 코드](tools/collect_target_frames.py) · [학생 안내서의 결과 파일 설명](../../../docs/assignment/student-guide.md#6-스스로-점검하기)

### 수동 주행과 전방 카메라 자동 촬영

main/M3의 신호등과 도로 배경을 수집할 때는 미션 없는 판을 연다. 무작위 미션의 보행자·차량·공사 콘을 담으려면 `./scripts/run-sim.sh`로 새 판을 연다.

프로젝트 루트에서 새 WSL 터미널 세 개를 연다. 각 터미널에서 실행할 ROS 명령 전에 아래의 두 환경 명령을 같은 셸에서 별도 줄로 실행한다. 세 터미널의 ROS domain을 맞춘다. 이미 자율주행 launch가 실행 중이면 그 터미널에서 Ctrl+C로 종료한 뒤 시작한다.

**터미널 1 — 미션 없는 시뮬레이터와 ROS 브릿지**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh --no-scenario
```

신호등이 남아 있는 판을 시작한다.

**터미널 2 — 전방 카메라 자동 촬영**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run team_07 record_frames
```

전방 카메라 첫 프레임을 받으면 저장하고 폴더와 파일명을 표시한다.

**터미널 3 — 키보드 수동 운전**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run team_07 teleop_keys
```

이 터미널에 포커스를 두고 영문 소문자로 운전한다.

`w`와 `s`는 목표 속도를 한 번에 0.5 m/s씩 올리거나 내린다. 정지 상태에서 `s`는 후진이다. `a`와 `d`는 왼쪽과 오른쪽으로 조향각을 0.1 rad씩 바꾼다. 키를 놓아도 목표값을 유지한다. **Space**는 속도와 조향을 모두 0으로 돌리고, `q`는 정지 명령을 보내고 종료한다. 촬영은 터미널 2에서 Ctrl+C로 마치면 저장 장수가 표시된다.

촬영기는 `/camera/image_raw`를 RELIABLE·depth 1로 구독한다. 약 0.5초마다 수신한 원본 해상도 640×480 영상을 무손실 PNG로 저장한다. Unity 창의 시점이나 화면에 그린 검출 상자는 들어가지 않는다. 실행할 때마다 `datasets/sim_frames/<촬영 시작 시각>/000001.png`부터 새로 쓴다. 판을 바꿀 때 촬영기도 다시 시작하면 나중에 주행 단위로 train/val/test를 나눌 수 있다. 수집 후에는 대상의 상자와 클래스 라벨을 붙인다. [촬영 코드](team_07/record_frames.py)

자율주행과 함께 수집하려면 터미널 3에서 키보드 명령 대신 아래 명령을 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch team_07 drive.launch.py
```

연속 카메라 메시지를 보관하려면 환경을 불러온 터미널에서 `ros2 bag record /camera/image_raw`도 사용할 수 있다. 나중에 시뮬레이터를 종료한 상태에서 새 터미널에서 촬영기를 먼저 켜고 `ros2 bag play <녹화 폴더>`를 실행하면 다시 운전할 필요 없이 PNG를 뽑을 수 있다. 새 터미널에서는 아래 환경 명령을 먼저 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
```

[ROS 2 Humble rosbag2 사용법](https://github.com/ros2/rosbag2/blob/humble/README.md#using-rosbag2)

구버전 배포본(`79d7de4`)의 `teleop_ackermann.py`와 `scripts/record_frames.py`가 이 작업의 출발점이다. 두 도구는 v2.0 배포에서 제거됐다. PC에 설치된 범용 `teleop_twist_keyboard`는 `/cmd_vel`에 `Twist`를 발행한다. 팀 키보드 도구는 시뮬레이터가 받는 `/cmd_ackermann`에 속도와 바퀴 조향각을 직접 보낸다. [키보드 조작 코드](team_07/teleop_keys.py)

### 수동 시연을 학습용으로 기록하기

이번 학습용 시연 1회는 고정 코스와 신호등이 있는 `--no-scenario` 판에서 수집한다. 팀 패키지를 처음 설치하거나 갱신한 뒤에는 프로젝트 루트에서 새 터미널을 열어 ROS 2 underlay를 먼저 불러오고, `ros2_ws`에서 빌드한다.

```bash
source /opt/ros/humble/setup.bash
cd ros2_ws
colcon build --symlink-install --packages-select team_07
```

빌드가 끝나면 프로젝트 루트로 돌아와 새로 만든 워크스페이스 overlay를 불러온다.

```bash
cd ..
source ros2_ws/install/setup.bash
```

실행할 때는 프로젝트 루트에서 새 터미널 세 개를 연다. 각 터미널에서 해당 블록의 세 줄을 위에서부터 실행한다.

**터미널 1 — 시뮬레이터와 ROS 브릿지**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh --no-scenario
```

Unity와 브릿지를 시작한다. 수동 시연 중 차량 명령은 키보드 노드 한 개가 담당하므로, 실행 중인 자율주행 launch는 먼저 종료한다.

**터미널 2 — 주행 시연 기록**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run team_07 record_demo
```

표시된 저장 경로를 확인한다. 카메라·카메라 정보, 휠 오도메트리, IMU, 앞·뒤·왼쪽·오른쪽 초음파를 구독한다.

**터미널 3 — 키보드 수동 운전**

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 run team_07 teleop_keys
```

기록기에 `/cmd_ackermann` 구독이 표시된 뒤 이 터미널에서 운전한다. `w/s`로 속도, `a/d`로 조향을 바꾼다.

종점에서는 Space로 제동하고 차가 멈춘 뒤 `q`로 키보드 노드를 종료한다. 이어서 기록기에서 Ctrl+C를 눌러 bag을 닫는다. 출력된 `datasets/driving_demos/<폴더>`에는 SQLite3 데이터와 rosbag 메타데이터가 있다. 환경을 불러온 터미널에서 `ros2 bag info <저장된 폴더>`로 토픽별 수량을 볼 수 있다. 한 bag에 한 판만 담는다. 리셋하기 전에 기록기를 종료한다. 전방 원본 영상만으로도 20 Hz에서 15분에 약 16.6 GB가 필요하다.

**학습 입력과 정답.** `iter_demo_samples`는 실제 속도·조향 명령을 수신한 시점에 이미 도착한 관측을 묶는다. 명령에는 ROS 헤더가 없어 bag 수신 시각을 기준으로 한다. 이 시각은 운전자가 키를 누른 정확한 시각과 차이가 날 수 있다. 원본 bag에는 메시지 전체가 들어간다. 정책에는 BGR 영상, 바퀴 전진 속도·회전율, IMU 자세·각속도·가속도, 초음파, 직전 유효 명령과 센서 유효성 정보를 준다. 같은 행의 현재 명령은 학습 정답이다.

```python
from team_07.demo_dataset import iter_demo_samples

for sample in iter_demo_samples(bag_path):
    observation = sample.observation
    target = sample.action
```

각 행동은 `float32[2]`이며 순서는 `[목표 속도(m/s), 앞바퀴 조향각(rad)]`이다. 예를 들어 운전자가 Space를 누르면 직전 입력에는 주행 중이던 명령이, 정답에는 `[0, 0]`이 올 수 있다. 초음파 배열의 순서는 앞·뒤·왼쪽·오른쪽이다. 유효한 4 m는 측정 범위 내 미검출이고, 유효한 4 m 미만 거리는 가까운 반사체를 뜻한다. 결측·오래된 측정에는 유효 마스크가 꺼진다. 무작위 미션이 없는 시연에서도 이 구분을 유지한다. 장애물에 대한 양보·제동은 별도의 주행에서 평가할 항목이다.

**모델 출력.** 실시간 정책을 연결할 때는 `ObservationBuffer.update(topic, message, receipt_ns)`에 라이브 센서와 직전에 실제로 보낸 명령을 넣는다. 같은 수신 시간축에서 다음과 같이 새 명령을 만든다.

```python
from team_07.policy_action import predict_command

command = predict_command(policy, live_buffer, now_ns)
publisher.publish(command)
```

`policy`는 관측 한 건을 받아 두 값을 예측하는 학습된 함수이고, `publisher`는 `/cmd_ackermann`의 단일 발행자다. 반환 형식은 수동 주행과 같은 `ackermann_msgs/msg/AckermannDrive`다. 필요한 센서 관측이 없거나 오래됐으면 0 명령을 반환한다. 시연의 행 번호·경과 시간·절대 위치와 정답 명령열은 이 추론 인터페이스에 들어가지 않는다. 수집과 학습 데이터 읽기는 모델 없이 실행할 수 있다. [기록기](team_07/record_demo.py) · [데이터 읽기](team_07/demo_dataset.py) · [행동 변환](team_07/policy_action.py)

### PC 설치 점검 기록

PC에서 `ros_tcp_endpoint`, `av_sim_bringup`, `team_07`을 새로 빌드했다. Unity v2.1은 RTX 3060으로 렌더링했고, `640×480 rgb8` 카메라를 30개 프레임 간격 기준 20.9 Hz로 수신했다. domain 7에서 `team_07_driver` 하나가 차량 명령을 발행했다. 이어서 팀 노드가 리셋을 마치고 `DRIVING` 상태에 들어간 뒤 40초까지 관찰했을 때 진행 거리는 0.0 m, 휠 속도와 명령 속도는 0.0 m/s였다. 출발 신호 색과 인식 결과를 같은 시각에 대조하는 것이 다음 주행 확인 항목이다.

이전 노트북에서는 제어·좌표 변환·경로 테스트 16개와 별도 domain 37의 ROS 연결 검사를 수행했다. 해당 환경에서는 Cyclone DDS를 사용했다.

EGM을 쓰는 순서와 후속 설계 주제는 [프로젝트 적용 안내](../../../docs/egm/README.egm.md)를 참고한다.
