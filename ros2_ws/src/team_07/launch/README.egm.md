# 팀 주행 실행 진입점 — EGM 문서

## Overview

[drive.launch.py](drive.launch.py)는 C++ `yolo_ros/yolo_node`, `team_07/driver`, `team_07/record_yolo`를 함께 시작한다. 차량 명령은 Driver가 발행한다. 실 테스트 모델은 전체 비교의 m001이며 [실행·5초 기록 안내](../README.egm.md#시뮬레이션-yolo-실-테스트와-5초-기록)를 따른다.

## Interface

- 현재 수동 데이터 수집은 [manual_collect.launch.py](manual_collect.launch.py)로 검출기·기록기만 시작하고, 별도 터미널에서 `ros2 run team_07 teleop_keys`로 운전한다. Driver나 리셋 서비스 호출은 시작하지 않는다. 결과는 `datasets/manual_yolo/<시작 시각_KST>/`다. [세 터미널 실행 명령](../README.egm.md#수동-운전으로-yolo-데이터-수집)
- 두 launch는 [yolo_launch.py](../team_07/yolo_launch.py)의 동일한 검출기·기록기 설정을 사용한다. 자율주행 진입점은 기존 `drive.launch.py`이며 수동 수집을 할 때는 이 실행을 먼저 종료한다.
- `generate_launch_description()`은 domain 환경 설정과 노드 실행을 담은 `LaunchDescription`을 반환한다.
- 임시 이름·기본 domain·순항값은 [settings.py](../team_07/settings.py)에 있다. 현재 이름은 `team_07_driver`, 기본 domain은 7, 순항은 5.0 m/s다.
- 이미 터미널에 `ROS_DOMAIN_ID`가 설정돼 있으면 그 값을 사용한다. 없으면 내부 기본값을 사용한다.
- 시뮬레이터와 팀 주행 터미널에서 각각 프로젝트 루트 기준으로 `source /opt/ros/humble/setup.bash`, `source ros2_ws/install/setup.bash`를 순서대로 실행한다. 첫 터미널에서 `./scripts/run-sim.sh`로 무작위 판을 시작하고 두 번째 터미널에서 `ros2 launch team_07 drive.launch.py`를 실행한다. 순항값은 패키지에서 설정한다.

## Invariants

- 차량 명령 발행자는 `Driver` 하나다. 실시간 검출은 C++ 경로 하나를 사용한다. 기본 파라미터는 Python 코드와 launch에서 정한다.
- C++ 노드는 설치된 `models/event_signal_5class_m001.onnx`를 사용한다. 이전 `event_signal_5class.onnx`도 보존한다. Hugging Face repo·filename은 빈 값이며 RGB detection·debug만 사용한다. 카메라는 RELIABLE·depth 1, confidence는 0.25, NMS IoU는 0.7이다. 정적 ONNX의 640×640 입력은 launch 크기만 바꾸어 변경되지 않는다.
- 기록기는 차량 명령을 발행하지 않는다. stamp·frame_id가 일치하는 원본·검출을 묶어 약 1초마다 PNG와 CSV·로그를 저장한다. 검출 자체는 1초 간격으로 줄이지 않는다.
- 노드 이름과 패키지 이름은 다르다. 노드 이름을 바꿔도 `team_07` 패키지의 launch 명령은 유지한다.
- 시뮬레이터·브릿지·팀 노드의 domain을 맞춘다. domain을 바꾸면 브릿지의 기존 실행 환경도 확인한다.

## Side Effects

- launch는 자식 프로세스의 domain 환경을 정하고 주행 노드를 시작한다. 노드는 odom·IMU 수신 뒤 리셋을 한 번 요청한다. 리셋 후 센서가 수신되면 카메라의 차로 경계와 신호 관측을 사용해 조향·속도를 결정한다.
- 프로젝트 루트에서 실행하면 `artifacts/yolo_sim_tests/<시작 시각_KST>/`를 만들고 ROS 노드 로그도 그 아래 `ros_logs/`로 보낸다. 원본은 `raw/`, 검출 표시는 `annotated/`, 객체와 샘플 기록은 CSV다.
- 현재 데스크톱 PC의 Ubuntu 22.04 WSL2 환경은 기본 Fast DDS를 사용하며, domain이 비어 있을 때 `~/.bashrc`에서 7을 적용한다. 새 장비에서는 해당 장비의 ROS·통신 환경을 확인하고 워크스페이스를 다시 빌드한다.

## Verification

[설치 후 launch 검사](../test/test_launch.py)는 별도 domain에서 가상 센서를 받아 차량 명령을 발행하는지 확인한다. main/M2의 실제 차로 검출은 `./scripts/run-sim.sh --no-scenario`로 시작한 판에서 확인한다. [패키지 실행 안내](../README.egm.md) · [주행 코드 설명](../team_07/README.egm.md)
