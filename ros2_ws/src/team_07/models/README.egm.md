# 차량 신호등 위치 검출과 점등색 판독

## 2026-11-30 m001 실 테스트 모델

현재 launch는 `event_signal_5class_m001.onnx`를 사용한다. 원본은 팀 `event_signal_5class.pt`이며 전체 비교의 m001, `training_results/yolo26s-FT-v1-history/20261129-044638-z752d3i2/weights/best.pt`와 동일한 추론 텐서다. 해당 실행 CSV의 best는 53 epoch다. 완료 후 제거된 checkpoint epoch -1을 실제 epoch로 해석하지 않는다.

FP32·opset 12·정적 `[1,3,640,640]`, 출력 `[1,9,8400]`, 다섯 클래스 순서를 보존했다. 표본 9장의 검출 78개가 PyTorch FP32와 CPU ONNX에서 모두 대응했다. 최대 좌표 차이는 0.0000611픽셀, confidence 차이는 0.00000316이다. 설치된 C++ CUDA와 기본 launch의 기록 연결도 저장 영상으로 확인했다. [변환·연결 근거](../../../../artifacts/yolo_sim_setup_20261130/README.egm.md)

`export_yolo_onnx.py`는 팀 models의 원본 `.pt`를 읽고 `settings.py`의 현재 ONNX 파일명으로 내보낸다. 실 테스트마다 내보내거나 학습할 필요는 없다. 이전 모델 `event_signal_5class.onnx`는 별도 파일로 보존한다. [실행·5초 기록](../README.egm.md#시뮬레이션-yolo-실-테스트와-5초-기록)

## 이전 ONNX 연결 기록

`event_signal_5class.onnx`는 SSD의 `yolo26s-FT-v1-history/weights/best.pt`(직접 확인한 epoch 96)를 변환한 모델이다. FP32·opset 12·정적 `[1,3,640,640]`이며 클래스는 person, car, traffic_cone, traffic_light, school_zone_sign 순서다. 모델과 비교 결과는 [적용 기록](../../../../docs/yolo-detection-review-and-next-steps.md#2026-11-30-ros-검출-연결과-균형-데이터-적용)에 모았다.

ROS 검출 경로는 C++ 내부에서 letterbox하고 결과를 원본 640×480 좌표로 복원한다. 팀 어댑터는 동일 header의 원본 BGR에서 OpenCV 색을 읽으므로 이 경로에 상하 80픽셀 보정을 다시 적용하지 않는다. `setup.py`가 ONNX를 설치하며 launch는 설치 경로를 사용한다. `.pt` 원본과 Python 학습 환경은 유지한다.

현재 내보내기 도구는 위 m001 원본과 새 ONNX 파일명을 사용한다. 모델을 바꿔 다시 내보낼 때에는 내부 설정을 맞춘 뒤 프로젝트 루트에서 실행한다. 학습을 시작하는 명령은 아니다.

```bash
.venv-yolo/bin/python ros2_ws/src/team_07/tools/export_yolo_onnx.py
```

설치 Ultralytics 8.4.208의 `nms=None`으로 기존 추론 헤드를 보존한다. `nms=False`는 다른 검출 헤드를 선택하므로 기존 비교 조건과 같지 않다. Python ONNX Runtime은 CPU 비교용이며 실제 ROS GPU 실행은 C++ vendor 런타임이 담당한다.

## 기존 Python 검출 경로와 색 판독 기준

이전 Python 경로는 BGR 카메라 영상을 640×640으로 전처리하고 YOLO로 차량 신호등과 보호구역 표지를 한 번에 검출한다. 640×480 AVSim 사진은 위아래에 80픽셀씩 회색 여백을 넣는다. 카메라 중심 좌우 31%, 위쪽 44%에 몸체 중심이 들어오는 차량 신호기 중에서 근거리 크기 조건을 먼저 적용한다. 640×480 기준 짧은 변 8픽셀, 긴 변 16픽셀 이상이어야 한다. 통과한 상자 중 신뢰도와 화면 중앙까지의 거리, 상자 높이로 하나를 고른다. 처리 창의 `signal ROI` 사각형이 위치 범위를 표시한다. 이 기준은 영상에서 보이는 크기를 사용하고, 미터 단위 거리를 추정하지 않는다. 같은 YOLO 추론에서 찾는 보호구역 표지는 이 신호 전용 ROI의 영향을 받지 않는다. OpenCV는 YOLO와 같은 640×640 BGR 영상에서 선택한 상자 안의 밝기·채도와 이어진 점등 영역을 보고 `red`, `yellow`(황색·주황), `green`을 판독한다. 전방 상자를 고르기 어렵거나 너무 작고 어두운 경우, 서로 다른 두 색이 비슷하게 강한 경우에는 `unknown`을 발행한다. 색 근거만 부족하면 선택했던 상자가 화면에 남는다. 주행 코드와 원본 표시 창에 전달할 때 상자를 카메라 좌표로 복원한다. [전방 후보 선택](../team_07/signal_state.py) · [박스 내부 판독](../team_07/signal_color_candidate.py)

ROS에서는 처리 창과 `/team/traffic_state` 토픽(`std_msgs/msg/String`)에서 상태를 확인한다. 새 터미널에서는 프로젝트 루트에서 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 topic echo /team/traffic_state --field data
```

이전 Python 주행 경로는 `event_signal_5class.pt`, `event_signal_7class.pt`, COCO `yolo26s.pt` 순으로 찾고 신호기·표지만 요청했다. 현재 주행에서는 이 자동 탐색을 제거하고 사용자 ONNX의 다섯 클래스를 받는다. 이전 모델의 시작·해제 표지도 신호 노드에서는 같은 표지 관측으로 해석한다. COCO 가중치에는 전용 보호구역 표지 클래스가 없어 그 가중치로는 표지 기반 구역 진입을 확인할 수 없다. [가중치 선택](../team_07/signal_state.py) · [학습 코드](../tools/finetune_yolo.py) · [5클래스 학습 자료](../../../../datasets/preprocessed/event_detection_5class_school_zone_sign_80_5_15/README.egm.md)

## 초기 판독기로 확인한 영상

기본 `yolo26s.pt`와 OpenCV를 함께 적용한 저장 영상에서 AVSim 정문은 초록·황색·빨강, 늦게 건너는 사람 예시는 빨강, 횡단 대기자 예시는 초록, 신호 없는 횡단보도 예시는 `unknown`이었다. [정문 황색 원본](../../../../datasets/sim_frames/20261125_140217_150689/000021.png) · [경로 통합 검사](../test/test_road_vision.py)

위치 검출과 색 판독을 구분하기 위해 기존 색 라벨의 원본 상자를 OpenCV에 직접 입력했다. 색별 96개씩인 시험 상자 288개에서 190개 정답, 28개 다른 색, 70개 `unknown`이었다. 이 중 폭이 높이의 1.5배 이상인 106개는 87개 정답, 6개 다른 색, 13개 `unknown`이었다. 가로형 빨강 48개 중 29개는 빨강, 6개는 황색, 13개는 미확정이었다. 가로형 황색 40개와 초록 18개는 모두 일치했다. 실제 주행에서는 YOLO의 상자 누락·오차와 전방 후보 선택도 결과에 영향을 준다. [검증 상자 결과](../../../../artifacts/main_m3/bbox_cv_balanced_val.csv) · [시험 상자 결과](../../../../artifacts/main_m3/bbox_cv_balanced_test.csv)

## 주행 코드의 OpenCV 색 판독

`forward_signal()`은 전방 상자를 고른 뒤 데이터셋 평가와 같은 OpenCV 함수를 호출한다. 초기 보정 단계에서는 640×640 시험 1,600개의 색 정답이 1,156개에서 1,280개로 늘었으나 빨강 → 초록 오판도 5개에서 10개로 늘어 당시에는 초기 판독기를 사용했다. 이후 독립 촬영 자료에서 색과 소등을 확인하고 보정본을 연결했다. [현재 판독기](../team_07/signal_color_candidate.py) · [색별 평가](../../../../artifacts/main_m3/cv_refinement/current_summary.csv)

저장된 무미션 AVSim 원본 60장에서는 육안으로 확인한 상자를 실제 전방 선택 함수에 넣었을 때 60장 모두 상자와 색이 일치했고 `inspect_road()`까지 같은 색이 전달됐다. 공개 도로 사진의 수치는 선택된 상자의 색 주석에 대해 집계한다. 완성된 팀 가중치의 위치 검출과 제동 동작은 통합 주행에서 확인할 항목이다. [프레임별 선택 결과](../../../../artifacts/main_m3/cv_refinement/forward_frames.csv)

## 이전 색 직접 검출 모델의 기록

`event_signal_baseline.torchscript`는 Jia98이 MIT로 공개한 신호등 YOLOv5s의 추론용 변환본이다. 배포 파일에서 확인한 클래스 순서는 red, yellow, green, off, wait_on이며, 같은 순서를 `event_signal_baseline.names`에 기록했다. 마지막 두 클래스의 예측만 있으면 출력은 `unknown`이다. 이 공개 모델의 학습 데이터 구성은 모델 카드에 명시되어 있지 않다. [원본 모델과 이용 조건](https://huggingface.co/Jia98/trafficlights)

변환에는 Ultralytics YOLOv5 v7.0 검출 네트워크 정의를 사용했다. 640×640 입력에서 원본의 중심 좌표·너비·높이는 그대로 사용하고, 객체 신뢰도와 클래스 확률을 곱해 현재 Ultralytics 검출 후처리 인터페이스에 맞게 출력 축을 옮겼다. 학습된 파라미터를 다시 최적화하지 않았다. 그래프는 FP32로 실행한다. [네트워크 소스](https://github.com/ultralytics/yolov5/tree/v7.0) · [YOLOv5 라이선스](event_signal_baseline_yolov5.LICENSE)

RTX 3060에서 같은 AVSim 정문 주행의 저장 프레임 000001, 000021, 000031을 각각 초록·황색·빨강으로 판독했다. 별도의 과제 예시인 늦게 건너는 사람은 빨강, 횡단 대기자는 초록, 신호 없는 횡단보도는 `unknown`이었다. 이 여섯 장은 추론 경로 확인 사례다. 희귀 황색을 포함한 새 9클래스 모델의 도로 주행 성능은 그 모델을 학습한 뒤 평가한다. [정문의 황색 신호 원본](../../../../datasets/sim_frames/20261125_140217_150689/000021.png)

공개 기준 모델을 색별 정답 상자가 31개씩인 검증 프레임 48장에도 적용했다. 전체 화면의 상자에서 같은 색과 IoU 0.50 이상으로 일치한 수는 빨강 25개, 황색 19개, 초록 19개였다. 신뢰도 기준은 0.25였다. 세 색의 미검출은 각각 6개, 12개, 12개였다. 이 집계는 전방 신호 하나를 고르기 전의 검출 성능이다. [색별 추가 검출과 재현율](../../../../artifacts/main_m3/bootstrap_balanced_val.csv)

원본 자료를 대량으로 저장하던 중 한 번 측정한 GPU 실행에서 첫 호출은 모델 초기화를 포함해 67.7초, 이어진 다섯 호출은 각각 7~10 ms가 걸렸다. 같은 실행에서 PyTorch 최대 할당량은 57 MiB, 최대 예약량은 86 MiB였다. Unity와 동시에 주행할 때의 전체 GPU 사용량·실시간 지연은 별도 측정이 필요하다.
