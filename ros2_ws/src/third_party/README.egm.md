# yolo_ros 외부 의존성

2026-11-30에 [mgonzs13/yolo_ros 커밋 3fa2c094b6671fa07965415973dc62c6832ff9b1](https://github.com/mgonzs13/yolo_ros/commit/3fa2c094b6671fa07965415973dc62c6832ff9b1)의 GitHub archive를 `yolo_ros/`에 추가했다. upstream 소스를 수정하지 않았으며 [MIT 라이선스](yolo_ros/LICENSE)와 각 패키지의 THIRD_PARTY_NOTICES를 보존했다. 팀 코드는 옆의 `team_07` 패키지에 둔다.

ROS Humble에서 `yolo_ros`, `yolo_msgs`, `yolo_bringup`, `yolo_onnxruntime_vendor`, `yolo_hfhub_vendor`를 빌드했다. [공식 빌드 문서](yolo_ros/docs/build.md)의 `ONNXRUNTIME_ROOT` 인터페이스를 사용한다. 기본 CUDA 13 tarball 주소가 404였으므로 동일 버전의 Microsoft 공식 [NuGet GPU Linux 1.28.0](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Linux/1.28.0) 배포본을 사용했다.

NuGet ZIP의 `buildTransitive/native/include/*`와 `runtimes/linux-x64/native/*.so`를 `ros2_ws/build/onnxruntime-gpu-1.28.0/include`와 `lib`로 추출했다. LICENSE와 ThirdPartyNotices.txt는 prefix 루트에 두었다. `libonnxruntime.so.1`은 `libonnxruntime.so`를 가리킨다. 현재 장비의 기존 `.venv-yolo` CUDA 13·cuDNN 9 라이브러리를 같은 lib 폴더의 링크로 참조한다. 이 prefix는 재빌드 입력이므로 일반 폐기 캐시처럼 삭제하면 안 된다. 다른 장비에서는 해당 장비의 호환 CUDA 라이브러리로 준비한다.

프로젝트 루트에서 아래 순서로 빌드했다. 런타임에는 추가 환경 래퍼나 다운로드 없이 두 setup을 직접 source한다. CMake의 vendor 전용 인자가 다른 패키지에서는 사용되지 않았다는 경고가 있었으며 빌드 5개는 성공했다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
avsim_ort_root="$PWD/ros2_ws/build/onnxruntime-gpu-1.28.0"
cd ros2_ws
MAKEFLAGS=-j4 colcon build --symlink-install --parallel-workers 2 --packages-up-to yolo_ros yolo_bringup --cmake-args -DONNX_GPU=ON -DONNX_CUDA_MAJOR=13 -DONNXRUNTIME_ROOT="$avsim_ort_root" -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
```

GPU 라이브러리는 workspace의 ament 환경 hook으로 로딩된다. Python의 `onnxruntime==1.23.2`는 내보내기 결과의 CPU 비교용으로, C++ 런타임 1.28.0과 별개다. 원본 .pt·ONNX 모델의 라이선스는 C++ 패키지의 MIT 라이선스로 대체되지 않는다. 선택 모델, 실제 CUDA 실행과 미검증 범위는 [통합 기록](../../../docs/yolo-detection-review-and-next-steps.md#2026-11-30-ros-검출-연결과-균형-데이터-적용)을 따른다.
