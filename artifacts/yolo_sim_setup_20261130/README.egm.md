# m001 시뮬레이션 실 테스트 실행 준비

2026-11-30 · main/M3 인식 실험 · 기존 주행 진입점에 5초 샘플링 추가

`ros2 launch team_07 drive.launch.py` 하나로 m001의 C++ CUDA 검출·기존 Driver·기록기를 실행한다. 시뮬레이터는 별도 터미널에서 제공된 `./scripts/run-sim.sh`로 시작한다. 두 터미널 모두 프로젝트 루트에서 Humble과 팀 workspace를 순서대로 source한다. [실행 명령과 저장 파일 설명](../../ros2_ws/src/team_07/README.egm.md#시뮬레이션-yolo-실-테스트와-5초-기록)

## 모델과 저장 설정

- 모델: 전체 비교 m001, `20261129-044638-z752d3i2/weights/best.pt`와 동일한 팀 `models/event_signal_5class.pt`.
- 설치 실행 모델: `models/event_signal_5class_m001.onnx`. 기존 `event_signal_5class.onnx`는 보존했다.
- FP32·opset 12·정적 batch 1·640×640, C++ CUDA provider, confidence 0.25·NMS IoU 0.7.
- 클래스: person, car, traffic_cone, traffic_light, school_zone_sign.
- 저장: 프로젝트 루트 기준 `artifacts/yolo_sim_tests/<시작 시각_KST>/`의 raw·annotated PNG, frames·detections·model CSV, session.log와 ros_logs.
- 기록 간격: 벽시계 단조 증가 시간으로 약 5초. 원본 ROS stamp·frame_id도 보존하며 검출 주기는 제한하지 않는다.
- 판별 상태: received, received_empty, missing, no_camera, camera_stale. 결과가 없을 때 검출 0개로 단정하지 않는다.
- 실시간 정답이 없어 F1·mAP를 자동 산출하지 않는다. 사용자의 F1 90% 목표 확인에는 원본에 붙인 정답과 동일 기준의 평가가 필요하다.

## 필요한 검사 결과

팀 패키지의 `colcon build --symlink-install --packages-select team_07`가 성공했다. 새 ONNX의 그래프·클래스 metadata·입출력 형식 검사와 CPU Runtime 로드를 통과했다. [내보내기 기록](export.log)

같은 표본 9장에서 PyTorch FP32와 CPU ONNX의 검출 78개가 모두 대응했다. 최대 상자 차이는 0.0000610352픽셀, confidence 차이는 0.00000315905다. AVSim 처리본은 기존 상하 여백을 제거한 640×480 원본으로 복원해 입력했다. [표본 비교](comparison.csv) · [검사 코드](compare.py) · [실행 기록](compare.log)

기록기 동작 검사 2개와 설치된 기본 launch 검사 1개가 통과했다. 5초 저장 간격, 원본 RGB→BGR 보존, 결과가 먼저 도착한 경우의 정합, 빈 결과·미수신·카메라 중단, 다른 frame_id 거부와 리셋 후 새 stream을 확인했다. [검사 로그](tests.log)

기본 launch 검사에서는 별도 domain 37에서 저장 빨강·초록 영상과 가상 odom·IMU·리셋 응답을 보냈다. C++ 로그의 `Using execution provider: cuda`, `classes=5 (ONNX metadata)`와 새 모델 경로를 확인했다. 빨강 정지 명령·초록 출발 명령·영상 중단 정지 명령과 `/cmd_ackermann` 발행자 하나를 확인했다. 실제 차량 제동 거리나 코스 완주 검사가 아니다.

기록 샘플은 0.134887초와 5.134947초에 저장되어 간격이 5.000060초였다. 첫 샘플은 검출 준비 중이라 missing, 두 번째는 원본·검출 stamp가 일치하고 신호기 3개가 기록됐다. 검출 지연 필드는 이미지·결과의 수신 시각 차이이며 순수 추론 시간이 아니다.

[저장 영상 검사 샘플 폴더](replay_sample_run) · [프레임 CSV](replay_sample_run/frames.csv) · [객체 CSV](replay_sample_run/detections.csv) · [기록 로그](replay_sample_run/session.log)

종료 시 기존 upstream C++ lifecycle context 경고가 출력됐지만 세 프로세스는 정상 종료했다. 이번에는 Unity를 새로 실행하거나 실제 주행·Unity 동시 VRAM을 측정하지 않았다. 기록 준비가 인식 성능 개선이나 F1 목표 달성을 뜻하지 않는다.
