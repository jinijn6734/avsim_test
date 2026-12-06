# 주행 노드와 공통 전처리 — EGM 문서

## Overview

main/M2에서 `Driver`는 전방 카메라로 확인한 오른쪽 차로의 경계를 따라 조향한다. `CampusRoute`는 odom과 IMU의 수신 상태를 확인하고 휠 오도메트리로 전진 거리를 누적한다. main/M3의 신호·정지선 대응과 보호구역 판단은 영상 관측과 이 이동량을 함께 사용한다. 교차로에서 진행 방향을 선택하고 정문 도착을 판정하는 기능은 구현이 남아 있다.

## Interface

| 파일·심볼 | 역할 |
|---|---|
| [settings.py](settings.py) | 자율주행·수동 조작·촬영 노드 이름, 기본 domain 7, 순항 5.0 m/s, 최대 조향각 0.6 rad |
| [route.py](route.py)의 `quaternion_yaw()` | 정규화한 유효 쿼터니언에서 방향각 계산 |
| `CampusRoute.on_odom()`·`on_imu()` | 출발점 기준 휠 오도메트리와 IMU 방향을 수신하고 전진 거리 누적 |
| `CampusRoute.update()`·`status()` | 출발 준비·센서 수신 상태, 휠 속도, 누적 전진 거리 조회 |
| [driver.py](driver.py)의 `to_bgr()`·`Driver.on_image()` | rgb8 영상의 행 여백을 처리해 BGR로 변환하고 인식 함수 호출 |
| `Driver.on_info()`·`on_range()` | 카메라 행렬과 전방 초음파 최근값 저장 |
| `Driver.decide()`·`tick()`·`main()` | 차로·신호·보호구역 관측에 따른 명령 결정, 20 Hz 발행, ROS 실행·종료 정리 |
| [road_vision.py](road_vision.py)의 `inspect_road()` | 영상에서 차로 경계·정지선·횡단보도·붉은 노면 판독 |
| [signal_state.py](signal_state.py)의 `SignalStateDetector` | YOLO 신호기 상자 선택, 상자 내부 OpenCV 점등색 판독, 지원하는 모델의 보호구역 표지 검출 |
| [yolo_scene.py](yolo_scene.py)의 `YoloFrames` | ROS 검출과 동일 stamp·frame_id의 BGR 원본을 결합하고 다섯 클래스 상자, 신호색·표지 관측을 전달 |
| [teleop_keys.py](teleop_keys.py) | 키보드의 목표 속도와 조향각을 유지해 `/cmd_ackermann`에 발행 |
| [record_frames.py](record_frames.py) | 전방 카메라 원본을 약 0.1초 간격으로 촬영 시작 시각별 폴더에 PNG로 저장 |
| [record_yolo.py](record_yolo.py) | 기본 launch에서 원본·YOLO 결과를 같은 header로 정합하고 약 1초마다 원본·검출 표시 PNG, 객체·상태 CSV와 로그를 저장 |
| [yolo_launch.py](yolo_launch.py) | 자율주행·수동 수집 launch가 공유하는 C++ 검출기와 기록기 노드 설정 |
| [control.py](control.py)의 `target_speed()`·`ramp()`·`SignalApproach`·`SchoolZone` | 곡선 감속, 가속 제한, 신호 대기와 보호구역 제한 속도 적용 |
| [image_preprocessing.py](image_preprocessing.py)의 `read_bgr()`·`letterbox_bgr()`·`LetterboxGeometry` | 오프라인 영상·라벨 변환과 예측 좌표 복원 |

기본 launch에서 `Driver`는 카메라 이미지·카메라 정보를 RELIABLE·depth 1로 구독한다. `/odom`, `/imu/data`, `/ultrasonic/front`도 구독하며 명령 발행은 `Driver` 하나가 맡는다. 전방 초음파값은 저장한다. 수동 촬영 시에는 `teleop_keys`가 단독으로 차량을 조작한다. `/team/route_state`는 팀 주행 상태를 출력한다.

현재 수동 수집용 `manual_collect.launch.py`는 Driver를 띄우지 않고 같은 m001 검출기와 `record_yolo`만 실행한다. 저장 루트는 `datasets/manual_yolo`이며 키보드 운전은 별도 터미널에서 실행한다. [수동 수집 안내](../README.egm.md#수동-운전으로-yolo-데이터-수집)

## Invariants

- `Driver`의 속도 파라미터는 `0 < speed <= 6`을 허용한다. `tick()`은 음수 목표 속도를 0으로 만들고 조향을 ±0.60 rad로 제한한다. `ramp()`의 기본 증가량은 호출당 0.06 m/s이며 감속은 바로 반영한다.
- 출발 전에 odom·IMU를 모두 기다리고 리셋 서비스를 한 번 요청한다. 응답 성공, 2 s 정착, 리셋 후 새 센서 수신, odom 원점에서 3 m 이내를 확인한다. 실패 응답은 `RESET_FAILED`로 정지한다.
- `progress_m`은 연속 odom 위치 사이의 이동량을 차의 전방 방향으로 투영해 양수만 합산한 값이다. 예를 들어 정지선이 앞 범퍼에서 3 m 거리에 보인 뒤 1 m 전진하면 남은 거리를 약 2 m로 추정한다. 휠 오도메트리의 미끄러짐·누적 오차가 이 추정에도 영향을 준다.
- 주행 중 odom 또는 IMU가 0.4 s 넘게 끊기면 각각 `STALE_ODOM`, `STALE_IMU`로 일시 정지한다. 센서가 복구되면 판단을 재개한다.
- `decide()`는 유효한 차로 경계가 있는 최근 영상에서 조향을 구한다. 조향에 따른 감속, 보호구역 제한 속도, 신호 감속·정지 순으로 속도를 제한한다. 영상 수신이 0.4 s 넘게 끊기거나 현재 영상에서 유효한 차로 경계를 얻지 못하면 정지 명령을 보낸다.
- ROS 검출 backend는 동일 영상에 결합된 결과도 0.4 s 안에 있어야 한다. 결과가 끊기면 차선 처리 자체를 유지하면서 목표 속도는 0으로 둔다. 프레임 버퍼는 최대 10개이며 stamp 역행·frame_id 변경·초기 리셋 때 신호와 보호구역 상태를 초기화한다. 사람·차량·콘은 `DetectedScene.objects`에 보관하며 검출만으로 정지를 결정하지 않는다.
- `letterbox_bgr()`는 BGR uint8 영상을 비율 유지·회색 여백으로 640×640에 맞춘다. `transform_labels()`가 라벨에도 같은 변환을 적용하고 `restore_boxes()`·`restore_keypoints()`가 원본 좌표로 복원한다. RGB·텐서·0~1 변환은 이 함수에서 중복 수행하지 않는다.

## 데이터셋 촬영의 경로 자료

이전 주행 코드에 있던 184개 경로점과 출발·도착 좌표는 데이터셋 촬영 도구 전용 자료로 옮겼다. 이 점들은 배포 원본의 도로 좌표와 현행 길 안내의 기숙사 구간을 대조해 구성했다. [촬영 도구 안내](../tools/README.egm.md)

## Side Effects

- 센서 콜백은 최근 odom 위치·방향·영상·거리를 저장한다. `tick()`은 차량 명령과 팀 상태 토픽을 발행한다.
- `record_yolo`는 검출 메시지와 영상 버퍼를 각각 10개로 제한하고 최근 0.4초의 일치 프레임을 저장한다. 결과 미수신과 빈 검출을 구분하며 카메라 중단 시 오래된 이미지를 새 샘플로 저장하지 않는다. 차량 명령은 발행하지 않는다.
- `CampusRoute`는 출발 준비 중 시뮬레이터 리셋을 요청한다. 센서 확인만 하려는 상황에서 주행 노드를 실행하면 이후 차량이 움직일 수 있다.
- `main()`은 종료 정리 시 ROS가 유효하면 정지 명령을 세 번 보낸다.
- 영상 전처리 도구의 `read_bgr()`는 디스크에서 영상을 읽는다. 주행 설정은 설치되는 Python 모듈에 둔다.

## Verification

[센서 상태 검사](../test/test_route.py)는 리셋·센서 중단과 odom 이동량 누적을 확인한다. [주행 판단 검사](../test/test_driver.py)는 영상 수신과 차로 인식에 따른 명령을 확인한다. [설치 후 launch 검사](../test/test_launch.py)는 별도 ROS domain에서 저장 영상, 가상 센서, 리셋 응답을 보내 카메라 연결과 단일 명령 발행을 확인한다. 실제 주행의 판정 기준은 [학생 안내서](../../../../docs/assignment/student-guide.md#6-스스로-점검하기)를 따른다.
