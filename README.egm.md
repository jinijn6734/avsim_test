# AVSim 팀 작업 저장소

ERICA 자율주행 과제의 `team_07` 주행 패키지와 데이터 수집·전처리·평가 코드, 진행 문서를 보관한다. [추후 진행 사항](추후진행사항.md) · [팀 패키지 설명](ros2_ws/src/team_07/README.egm.md)

과제 안내서, 시뮬레이터, ROS 브릿지, 배포 실행 스크립트는 [과제 배포 저장소](https://github.com/ingyu0808/avsim-assignment)에서 관리한다. 구버전 분석에는 팀이 작성한 분석문과 출처 목록을 담았다. 기존 문서의 배포 자료·실험 산출물 링크는 해당 자료가 있는 원본 작업 폴더에서 확인한다.

## 첫 업로드

GitHub에 `jinijn6734/avsim_test`를 **비공개 빈 저장소**로 만든 뒤, 기존 AVSim 작업 폴더에서 아래 명령을 실행한다. 로컬 `avsim_test/`의 `origin`은 이 주소로 설정되어 있다. 첫 커밋 후보는 스테이징되어 있다.

```bash
git -C avsim_test diff --cached --stat
git -C avsim_test commit -m "Add team_07 AVSim project"
git -C avsim_test push -u origin main
```

## 이후 변경분 반영

개발과 주행은 기존 AVSim 작업 폴더에서 이어간다. 그 폴더의 팀 파일은 아래 명령으로 `avsim_test/`에 복사한다. 첫 줄의 출력에서 복사 대상을 확인한 뒤 두 번째 줄을 실행한다. 같은 경로의 파일은 원본 작업 폴더의 내용으로 갱신된다. 원본에서 삭제하거나 이름을 바꾼 파일은 개인 저장소에서도 직접 정리한다.

```bash
git -c core.quotePath=false ls-files --others --exclude-standard
git ls-files --others --exclude-standard -z | rsync -a --from0 --files-from=- ./ avsim_test/
git -C avsim_test status --short
```

## 다른 환경에서 실행

과제 배포 저장소를 준비하고 개인 저장소의 팀 파일을 배포 작업 폴더의 같은 상대 경로에 배치한다. `ros2_ws/src/third_party/yolo_ros/`와 `ros2_ws/src/team_07/models/event_signal_5class_m001.onnx`를 별도로 준비한 뒤 워크스페이스를 빌드한다. 설치·실행 순서는 배포 학생 안내서와 팀 문서를 따른다. 학습과 과거 실험 재현에는 해당 데이터·가중치·산출물도 별도로 필요하다. [외부 의존성](ros2_ws/src/third_party/README.egm.md) · [모델 설명](ros2_ws/src/team_07/models/README.egm.md)

데이터셋 원본·라벨·영상, rosbag, 가상환경, ROS 빌드 결과, 가중치, 학습 결과와 주행 로그는 로컬에 보관한다. `datasets/`에는 팀 수집 코드·설명과 수집 주행에 쓰는 소형 `reference_course.csv`가 있다.
