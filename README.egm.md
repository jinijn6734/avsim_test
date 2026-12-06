# team_07 Ubuntu 이전 안내

새 Ubuntu에서 설치와 실행 확인을 Codex에 맡길 때는 [Codex 설정 인계서](UBUNTU_NATIVE_CODEX_SETUP.md)를 전달한다.

| 경로 | 이전 내용 |
|---|---|
| `ros2_ws/src/team_07/` | 제출용 ROS 패키지, launch, 현재 주행에 사용하는 `models/event_signal_5class_m001.onnx` |
| `ros2_ws/src/third_party/` | 고정 버전의 `yolo_ros`, `yolo_msgs`, C++ 빌드 의존성 소스와 라이선스 |
| `docs/` | 팀 기술 문서와 진행 기록 |

현재 개발 우선순위는 main/M2의 카메라 지역 경로 생성, Pure Pursuit 조향, 곡률 기반 감속이다. 기존 Driver의 영상 기반 차로 조향과 신호·보호구역 판단을 옮긴다. [추후 진행 사항](docs/추후진행사항.md) · [팀 패키지 설명](ros2_ws/src/team_07/README.egm.md)

## Ubuntu 작업 폴더 구성

개인 저장소의 이전 범위를 커밋하고 푸시한 뒤 Ubuntu 22.04에서 과제 배포본과 개인 저장소를 각각 복제한다. 아래 복사는 커밋에 들어 있는 세 경로의 파일만 대상으로 한다. 과제 안내서·Unity·ROS 브릿지는 기존 배포 경로에서 준비한다. [학생 안내서](https://github.com/ingyu0808/avsim-assignment/blob/main/docs/assignment/student-guide.md)

```bash
git clone https://github.com/ingyu0808/avsim-assignment.git
cd avsim-assignment
git clone https://github.com/jinijn6734/avsim_test.git avsim_test

git -C avsim_test ls-files -z -- docs ros2_ws/src/team_07 ros2_ws/src/third_party |
  rsync -a --from0 --files-from=- avsim_test/ ./
```

데이터셋, 촬영 전용 코드, 실험 산출물, 다른 체크포인트, 가상환경과 기존 빌드 결과는 원래 작업 폴더에 보관한다. 일부 기술 문서가 참조하는 과거 자료는 그 폴더에서 확인한다.

## 새 환경에서 빌드 및 실행

과제 배포본의 `./scripts/get-sim.sh`와 `./ros2_ws/setup_deps.sh`를 학생 안내서에 따라 실행한다. 주행 launch는 CUDA 추론을 사용한다. 새 장비에 호환 CUDA·cuDNN과 ONNX Runtime GPU를 준비하고, `include/`와 `lib/`를 담은 설치 경로를 `ONNXRUNTIME_ROOT`에 전달한다. 다음 예시는 그 경로를 `~/.local/onnxruntime-gpu-1.28.0`로 준비한 경우다. [외부 라이브러리 안내](ros2_ws/src/third_party/README.egm.md)

```bash
source /opt/ros/humble/setup.bash
avsim_ort_root="$HOME/.local/onnxruntime-gpu-1.28.0"
cd ros2_ws
colcon build --packages-up-to av_sim_bringup team_07 --cmake-args -DONNX_GPU=ON -DONNXRUNTIME_ROOT="$avsim_ort_root" -DBUILD_TESTING=OFF
```

시뮬레이터와 주행 노드는 각각 새 터미널에서 프로젝트 루트로 이동하고 두 setup을 순서대로 적용해 실행한다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
./scripts/run-sim.sh
```

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
ros2 launch team_07 drive.launch.py
```

제출 ZIP은 `ros2_ws/src/team_07/`을 기준으로 별도로 준비한다. 현재 빌드는 같은 워크스페이스의 `yolo_ros`와 `yolo_msgs`를 사용하므로 평가 환경에도 해당 의존성이 필요하다.
