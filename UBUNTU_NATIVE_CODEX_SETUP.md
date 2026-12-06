# Native Ubuntu 설정 인계서

## Codex에 전달할 요청

> 이 문서를 기준으로 Native Ubuntu에 AVSim 과제 환경을 구성해 주세요. 과제 배포본 위에 개인 저장소의 `team_07`, 외부 라이브러리, 팀 문서를 배치하고 새 ROS 워크스페이스를 빌드해 주세요. 시뮬레이터 영상 수신, CUDA 검출, 팀 차량 명령 발행까지 짧게 확인하고 실제 확인한 결과와 남은 문제를 보고해 주세요.

## 1. 현재 환경과 작업 경로 확인

- 과제 기준은 Ubuntu 22.04, ROS 2 Humble, 시스템 Python 3.10, NVIDIA GPU와 드라이버다. 새 장비의 OS 버전, CPU 아키텍처, GPU·드라이버와 ROS 설치 여부를 확인한다. `nvidia-smi`의 CUDA 표시와 실제 설치된 CUDA 런타임은 각각 확인한다.
- 과제 배포 저장소는 `https://github.com/ingyu0808/avsim-assignment.git`, 팀 파일 저장소는 `https://github.com/jinijn6734/avsim_test.git`이다. 이미 복제된 폴더가 있으면 현재 원격 주소, 브랜치, 로컬 변경을 먼저 확인한다. 개인 저장소 접근에는 사용자 계정의 권한을 사용한다.
- 배포 폴더가 이번 설정의 작업 루트다. 시뮬레이터와 ROS 브릿지는 여기에서 실행한다. WSL의 가상환경과 `ros2_ws/build`, `install`, `log`는 새 Ubuntu에서 다시 만든다. [과제 학생 안내서](https://github.com/ingyu0808/avsim-assignment/blob/main/docs/assignment/student-guide.md)

## 2. 팀 파일 배치

두 저장소가 모두 없는 경우의 예시다. 기존 폴더가 있으면 그 경로를 사용한다. 개인 저장소를 다른 위치에 복제했다면 두 번째 블록의 `avsim_test` 경로를 그 위치로 바꾼다.

```bash
git clone https://github.com/ingyu0808/avsim-assignment.git
cd avsim-assignment
git clone https://github.com/jinijn6734/avsim_test.git avsim_test
```

```bash
git -C avsim_test ls-files -z -- docs ros2_ws/src/team_07 ros2_ws/src/third_party |
  rsync -a --from0 --files-from=- avsim_test/ ./
test -s ros2_ws/src/team_07/models/event_signal_5class_m001.onnx
```

기존 팀 작업본 위에 배치하는 경우 `rsync`에 `--dry-run --itemize-changes`를 먼저 적용해 겹치는 파일을 확인한다. 현재 주행에 필요한 가중치는 m001 ONNX 하나다. `datasets/`, 학습 체크포인트, 촬영용 코스와 수집 스크립트는 이번 실행에 필요하지 않다. [개인 저장소의 이전 범위](README.egm.md)

## 3. 의존성 설치와 빌드

1. Humble을 설치하고 배포 폴더에서 `./ros2_ws/setup_deps.sh`와 `./scripts/get-sim.sh`로 기본 ROS 의존성과 시뮬레이터를 준비한다.
2. 팀 주행 launch가 `cuda`를 요청하므로 새 장비에 맞는 CUDA·cuDNN·GPU용 ONNX Runtime을 조합한다. 이전 WSL에서는 CUDA 13, cuDNN 9, ONNX Runtime GPU 1.28.0을 사용했다. 새 장비의 GPU와 드라이버가 이 조합을 지원하는지 확인한 뒤 적용한다. 기존 기록의 `.venv-yolo` 링크 대신 새 장비에서 로딩할 수 있는 라이브러리를 사용한다.
3. ONNX Runtime의 `include/`와 `lib/libonnxruntime.so`가 있는 경로를 빌드에 넘긴다. 빌드 오류가 나면 첫 실패 패키지와 오류를 확인하고 필요한 의존성부터 해결한다. [팀 외부 라이브러리 기록](ros2_ws/src/third_party/README.egm.md) · [포함된 yolo_ros 빌드 문서](ros2_ws/src/third_party/yolo_ros/docs/build.md)

아래는 ONNX Runtime GPU 1.28.0을 `~/.local/onnxruntime-gpu-1.28.0`에 설치한 경우다. 브릿지에 필요한 `av_sim_bringup`과 팀 패키지를 함께 빌드한다. 최초 빌드에는 Humble만 먼저 불러온다.

```bash
source /opt/ros/humble/setup.bash
avsim_ort_root="$HOME/.local/onnxruntime-gpu-1.28.0"
cd ros2_ws
colcon build --packages-up-to av_sim_bringup team_07 \
  --cmake-args -DONNX_GPU=ON -DONNXRUNTIME_ROOT="$avsim_ort_root" -DBUILD_TESTING=OFF
```

## 4. 짧은 실행 확인

새 터미널마다 프로젝트 루트에서 두 setup을 순서대로 적용한다. 아래 예시는 공통 `ROS_DOMAIN_ID`로 팀 기본값 7을 사용한다. 이미 작업용 domain을 정했다면 세 터미널에 같은 값을 적용한다.

터미널 1에서 시뮬레이터를 띄운다. 이 인계의 기본 주행 확인은 배포 실행을 사용한다. 이후 main/M2 차선 검출을 개발할 때는 별도로 `--no-scenario` 판을 사용한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=7
./scripts/run-sim.sh
```

터미널 2에서 설치된 ONNX를 확인하고 팀 주행을 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=7
test -s "$(ros2 pkg prefix --share team_07)/models/event_signal_5class_m001.onnx" &&
  ros2 launch team_07 drive.launch.py
```

터미널 3에서 영상, 검출, 차량 명령을 확인한다. 각 `ros2 topic hz`는 수신을 확인한 뒤 `Ctrl+C`로 끝내고 다음 명령으로 넘어간다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
export ROS_DOMAIN_ID=7
ros2 topic hz /camera/image_raw
ros2 topic hz /yolo/cam0/detections
ros2 topic info /cmd_ackermann --verbose
ros2 topic hz /cmd_ackermann
```

카메라는 20 Hz 안팎인지 확인한다. Unity 창과 팀 영상 처리 창을 확인하고, 검출 토픽 수신과 로그의 CUDA 실행 정보를 함께 확인한다. 차량 명령은 `team_07_driver` 한 노드에서 실제로 발행하는지 확인한다. 카메라가 보이지 않으면 브릿지 상태와 domain부터 대조한다. CUDA 초기화나 추론에 실패하면 사용 중인 ONNX Runtime과 CUDA·cuDNN 로딩 오류를 함께 확인한다.

## 5. 완료 보고

- 사용한 과제·팀 커밋, 장비와 설치한 GPU 런타임 버전, 빌드 결과를 적는다.
- 카메라 수신율, CUDA 검출 성공 여부, 차량 명령 발행 여부를 관측값으로 적는다. 짧은 실행 확인 범위와 과제 완주 여부를 구분한다.
- 범위는 환경 복원과 기본 실행 확인까지다. 주행 알고리즘 수정, 모델 학습, 전체 코스 채점, Git 커밋·푸시는 사용자 요청이 있을 때 진행한다.
