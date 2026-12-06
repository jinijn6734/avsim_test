# 사용자 수동 운전 기반 YOLO 데이터 수집

2026-11-30 사용자 결정에 따라 자율주행 재출발 수정은 보류하고 직접 운전하면서 원본을 수집하는 흐름을 추가했다. 주행 제어 코드의 차선·신호 로직은 수정하지 않았다.

수집 실행은 `ros2 launch team_07 manual_collect.launch.py`, 운전은 별도 터미널의 `ros2 run team_07 teleop_keys`다. 시뮬레이터는 제공된 `./scripts/run-sim.sh`로 실행한다. 새 터미널마다 프로젝트 루트에서 Humble과 팀 workspace를 순서대로 source한다. [전체 명령](../../ros2_ws/src/team_07/README.egm.md#수동-운전으로-yolo-데이터-수집)

수집 launch는 m001 C++ 검출기와 기존 5초 기록기만 시작하며 자동 Driver·리셋·차량 명령을 시작하지 않는다. 자율주행 실행은 먼저 종료하고 키보드 노드 하나만 `/cmd_ackermann`을 발행하게 한다. 두 launch의 검출기·기록기 설정은 `team_07/yolo_launch.py`에서 공유한다.

파일은 `datasets/manual_yolo/<시작 시각_KST>/`의 raw·annotated PNG와 frames·detections·model CSV, session.log·ros_logs에 저장한다. 카메라 원본과 검출 결과를 stamp·frame_id로 정합하며 검출 자체는 계속 수행한다. 저장된 YOLO 예측은 정답이 아니며 원본에 사람이 라벨을 확인해야 학습 자료로 쓸 수 있다. 이번에 라벨·분할·학습은 만들거나 실행하지 않았다.

팀 패키지 빌드가 성공했고, 별도 domain 39에서 저장 초록 영상만 보내는 수집 launch 검사 1개가 통과했다. C++ 로그의 CUDA provider·5클래스 metadata, 5초 간격 PNG와 CSV 저장, 같은 stamp의 원본·검출을 확인했다. Driver 노드가 없고 `/cmd_ackermann` 발행자도 0개였으므로 이 launch 자체는 운전을 시작하지 않았다. 키보드 노드는 기존 코드를 재사용하며 실제 Unity 운전은 사용자가 수행한다. [검사 로그](tests.log) · [검사 코드](../../ros2_ws/src/team_07/test/test_manual_collect.py)

종료 시 기존 C++ lifecycle context 경고가 있었지만 두 프로세스는 정상 종료했다. 이번 작업에서 새 Unity 판이나 실제 수동 운전은 실행하지 않았다.
