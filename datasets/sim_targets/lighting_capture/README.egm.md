# 저속 조명 데이터 수집

전방 카메라 원본을 저속으로 촬영하고 영상 시각, 가장 최근 휠 오도메트리와 IMU 방향을 함께 기록한다. 수집용 주행기는 공개된 판의 결과와 촬영용 기준 코스를 읽어 미션에 접근한다. 이 디렉터리는 팀 제출 패키지 밖에 있다. 최종 미션 노드의 입력은 실행 시점까지 받은 센서 관측이다. 시드·경로 거리·미션 배치 정보는 촬영 계획과 분할 확인에만 쓴다.

## 새 촬영 묶음

프로젝트 루트에서 터미널 두 개를 사용한다. 아래는 이미 촬영한 시드의 공식 계획을 재사용하는 예다. 같은 시드의 새 영상은 기존 시드와 같은 분할에 둔다. 새 시드를 사용할 때는 먼저 그 판의 공식 결과를 보관해 계획 입력을 준비한다. 매번 새 출력 폴더를 사용한다. 촬영 노드가 차량 명령을 발행하므로 같은 도메인에서는 이 노드 한 개만 차량을 조작한다.

터미널 1에서 시뮬레이터와 제공된 ROS 브릿지를 시작한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
mkdir -p datasets/sim_frames/lighting_next_1157375693
LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=4 ./scripts/run-sim.sh --headless --seed 1157375693 --result "$PWD/datasets/sim_frames/lighting_next_1157375693/scenario_result.json"
```

터미널 2에서 카메라·오도메트리·IMU 수신 후 차량이 움직인다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch datasets/sim_targets/lighting_capture/capture.launch.py plan:="$PWD/datasets/sim_frames/avsim_low_speed_lighting_v1/seed_1157375693/scouted_result.json" output:="$PWD/datasets/sim_frames/lighting_next_1157375693" finish_m:=780 split:=train
```

차량은 일반 구간에서 1.35 m/s, 사건·신호 접근에서 최대 0.75 m/s를 목표로 한다. 센서가 끊기면 정지 명령을 내보낸다. 수집이 끝나면 이번 판의 시뮬레이터를 정상 종료하여 공식 결과와 계획의 시드를 대조한다. 이는 데이터 촬영용 경로이며 공식 완주 점수와 분리해 기록한다.

## 원본에서 학습 자료까지

- `raw/`에 640×480 RGB 카메라 원본을 PNG로 저장하고 `raw-index.csv`에 영상 시각·속도·방향·시드를 적는다. 영상 시각이 최소 0.35초 떨어지고 일반 구간 0.78 m, 관찰 구간 0.43 m 전진 또는 3.5° 방향 변화가 있으면 저장한다. 관찰 구간에서 대기하면 1.6초 간격으로 바뀐 프레임도 기록한다. 같은 픽셀은 비교 후 중복을 제외한다.
- 주행별 원본을 학습용 PNG로 먼저 변환한다. 640×480 영상을 그대로 두고 위아래에 회색 80픽셀씩 넣어 640×640으로 맞춘다. [전처리 도구](../../../ros2_ws/src/team_07/tools/preprocess_avsim_review_images.py) · [프레임별 실제 크기와 여백](../../preprocessed/avsim_low_speed_lighting_v1_640/frames.csv)
- 그 PNG에서 보이는 사람·승용차·콘·차량 신호등 몸체·보호구역 판재를 직접 표시한다. 좌상단을 (0, 0)으로 두고 상자의 오른쪽과 아래쪽 좌표는 끝 픽셀 다음 위치로 적는다. 예를 들어 원본의 (100, 40) 지점이 학습 이미지에서는 (100, 120)에 있다. 상자는 카메라 내용이 있는 80 ≤ y < 560 안에 표시한다.
- 기록 위치는 `datasets/prepared/avsim_low_speed_lighting_v1/reviews_640/<seed>/`다. 열은 `seed,file,boxes_640,start,end,lighting,note`이며 상자마다 `class_id xmin ymin xmax ymax`를 적는다. 프레임별로 직접 확인한 조명도 기록한다. 이전 640×480 좌표는 비교용 초안으로 보관하고, PNG 검수를 마친 프레임에서만 YOLO 라벨을 만든다. [640 기준 YOLO 라벨 저장](../../../ros2_ws/src/team_07/tools/export_avsim_canvas_labels.py)
- 같은 주행은 한 분할에 둔다. 학습 릴리스는 검수한 PNG와 640 기준 상자를 사용한다. OpenCV는 이 PNG에서 차량용 신호기 박스 안의 실제 점등색을 읽는다. [학습 묶음 준비](../../../ros2_ws/src/team_07/tools/prepare_avsim_lighting_batch.py)
