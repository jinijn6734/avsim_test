# main/M3·sub 신호 색 YOLO 학습 데이터

같은 YOLO가 빨강·노랑·초록 신호등과 여섯 가지 이벤트 대상을 검출한다. 새 데이터는 고유 이미지 11,120장을 정확히 80/5/15로 나눴다. 과제 예시 9장을 train에 넣고 이전 7클래스의 촬영 그룹과 분할을 이어받았다. [기존 7클래스 데이터](../event_detection_80_5_15/README.egm.md) · [과제 신호 규칙](../../../docs/assignment/student-guide.md#4-주행-코스)

| 분할 | 이미지 | 비율 |
|---|---:|---:|
| train | 8,896 | 80% |
| val | 556 | 5% |
| test | 1,668 | 15% |

## 신호 색 비율

train에서 빨강·노랑·초록 상자를 각각 **856개** 선택했다. 고유 사진을 골라 세 색이 전체 train 신호등 상자에서 각각 3분의 1이 되도록 했다. 학습 로더는 이 train의 각 사진을 한 번씩 읽는다. 비율은 Mosaic 같은 학습 증강 전의 값이다. val과 test의 비율은 촬영 분할별 실제 색 분포다. [클래스별 통계](class_stats.csv)

| 신호 색 | train 상자 / 이미지 | val 상자 / 이미지 | test 상자 / 이미지 |
|---|---:|---:|---:|
| 빨강 | 856 / 374 | 458 / 254 | 940 / 671 |
| 노랑 | 856 / 536 | 31 / 20 | 96 / 83 |
| 초록 | 856 / 392 | 442 / 240 | 564 / 479 |

한 이미지에서 여러 신호등이 켜질 수 있으므로 색별 이미지 수는 서로 겹칠 수 있다. 상자별 색 라벨은 신호등 몸체 전체에 지정했다. 차로 방향과 진행 허용 여부는 주행 판단이 별도로 정한다.

## 신호 색 균형 진단 목록

기본 val·test 안에서 전체 프레임을 골라 각 색의 정답 상자 수가 같은 진단 목록을 만들었다. CSV의 `image`와 `label`은 이 폴더 기준의 전체 영상과 전체 라벨 경로다. 한 목록에서 같은 프레임은 한 번만 사용한다. Unity 정문 프레임 세 장은 val 진단 목록에도 들어 있다. 기본 학습은 전체 val을 사용한다. [균형 진단 목록](balanced_color_evaluation.csv)

| 진단 분할 | 전체 프레임 | 빨강 상자 | 노랑 상자 | 초록 상자 |
|---|---:|---:|---:|---:|
| val | 48 | 31 | 31 | 31 |
| test | 156 | 96 | 96 | 96 |

## 이벤트 대상

train 상자 비율의 분모는 사람·차량·콘·신호·횡단보도·표지를 모두 합친 라벨 수다. 보호구역 시작·해제와 val 횡단보도는 대표 장면 수가 적다. [전체 목록](manifest.csv)

| ID | 클래스 | train 상자 | train 전체 상자 비율 | val 상자 | test 상자 |
|---:|---|---:|---:|---:|---:|
| 0 | `person` | 9,405 | 30.281% | 600 | 868 |
| 1 | `car` | 14,383 | 46.309% | 1,523 | 4,969 |
| 2 | `traffic_cone` | 4,075 | 13.120% | 246 | 686 |
| 3 | `traffic_light_red` | 856 | 2.756% | 458 | 940 |
| 4 | `traffic_light_yellow` | 856 | 2.756% | 31 | 96 |
| 5 | `traffic_light_green` | 856 | 2.756% | 442 | 564 |
| 6 | `crosswalk` | 621 | 1.999% | 5 | 229 |
| 7 | `school_zone_start` | 4 | 0.013% | 1 | 1 |
| 8 | `school_zone_end` | 3 | 0.010% | 1 | 1 |

## 색 주석과 분할

- S²TLD는 XML의 `red`, `yellow`, `green` 상자를 원본 좌표에서 옮겼다. `off`, `wait_on`에 세 색을 배정하지 않았다. 기존 720p 촬영 폴더는 train, 1080p의 날짜 그룹은 기존 val·test에 남겼다. [저자 배포](https://github.com/Thinklab-SJTU/S2TLD)
- Bosch는 RGB 사진과 공식 YAML에서 `Red`, `Yellow`, `Green`으로 명시된 상자를 옮겼다. 방면 화살표, `RedYellow`, 꺼진 신호는 지원 색 상자로 사용하지 않았다. 원본 학습 bag 그룹과 공식 시험 주행을 구분하고 시험 주행은 간격을 두고 선택했다. [원본 주석](https://github.com/bosch-ros-pkg/bstld) · [후보 사진 목록](../../prepared/event_additions/bosch_color_frames.txt)
- BDD100K는 원본에서 `trafficLightColor`를 읽었다. 원본 검증 릴리스에서 얻은 서로 다른 영상의 10초 사진을 프로젝트 내부 용도로 분할했다. S²TLD와 BDD100K의 색 라벨에는 방향 화살표를 구분하는 별도 값이 없다. [BDD100K 라벨 형식](https://github.com/bdd100k/bdd100k/blob/master/doc/source/format.rst) · [사진과 원본 주석](../../public/bdd100k/val_color_subset/manifest.csv)
- 과제·COCO·Open Images 등은 눈으로 확인한 차량 신호등의 색을 표시했다. 신호 상자는 있으나 색을 확인하지 못한 기존 일반 장면은 제외했다. 필요한 과제·표지 예시에 함께 보이는 불확실한 신호는 색 라벨을 배정하지 않았다. 기존 사람·차량·콘·횡단보도·보호구역 표지 라벨은 출처별 표시 범위를 따른다. [확인한 신호 상자 행](../../prepared/event_additions/signal_color_review.csv)
- 저장된 미션 없는 Unity 주행에서 초록 `000001`, 노랑 `000021`, 빨강 `000031` 프레임을 묶어 val에 넣었다. 가장 가까운 진행 방향 신호의 몸체와 전방 횡단보도를 표시했다. 세 장은 같은 정문 신호를 서로 다른 시점에서 찍은 영상이다. [주행 결과](../../sim_frames/20261125_140217_150689/result.json) · [원본과 라벨 목록](../../prepared/event_additions/avsim_signal_validation/manifest.csv)

train은 촬영 순서가 있는 출처에서 가까운 노랑 후보를 줄이고, 같은 수에 도달할 때까지 순수 빨강·초록 장면을 추가했다. 같은 사진에서 클래스와 좌표가 같은 중복 라벨을 제거했다. 폭이 높이의 1.5배 이상인 상자를 가로형 후보로 센 결과 노랑은 train 13개, val 1개, test 40개다. [출처별 이미지 수](source_stats.csv) · [가로형 후보 수](class_stats.csv)

## 사용자 직접 학습

이 스크립트는 로컬 v7 `best.pt`에서 시작해 9클래스 데이터의 train과 val을 읽는다. `hsv_h=0.0`으로 색상 자체를 바꾸는 학습 증강을 끈다. 입력은 공통 OpenCV 640×640 비율 유지 전처리를 쓰고 색 판정은 YOLO 출력이 담당한다. 성공적으로 완료된 9클래스 best는 새 학습 폴더에 저장되며 팀 패키지의 `models/event_signal_trained.pt`에도 복사한다. [학습 코드](../../../ros2_ws/src/team_07/tools/finetune_yolo.py) · [YOLO 설정](data.yaml)

```bash
.venv-yolo/bin/python ros2_ws/src/team_07/tools/finetune_yolo.py
```

분할을 다시 만들 때는 저장된 원본과 후보 목록을 사용한다. [준비 코드](../../../ros2_ws/src/team_07/tools/prepare_signal_color_detection.py)

```bash
/usr/bin/python3 ros2_ws/src/team_07/tools/prepare_signal_color_detection.py
```
