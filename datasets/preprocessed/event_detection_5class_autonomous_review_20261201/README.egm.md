# 자동 주행 보정 자료를 추가한 5클래스 데이터셋

2026-12-01 작성. 기존 [공개 보호구역 포함 5클래스 자료](../event_detection_5class_public_school_zone_80_5_15/README.egm.md)에 실제 자동 주행에서 보정한 96장·144상자를 추가했다. [보정 근거와 원본 대조 그림](../../prepared/avsim_autonomous_review_20261201/README.egm.md)

## 두 학습 목록

기존 학습에서는 전체 train 중 균형을 위해 선별한 1,159장을 사용했다. 이 선택을 이어갈 수 있는 구성과 전체 train을 사용하는 구성을 함께 준비했다.

| 설정 | train 입력 | 기존 이미지 | 새 보정 이미지 | 실제 train 합계 |
|---|---|---:|---:|---:|
| [data_balanced_plus_reviewed.yaml](data_balanced_plus_reviewed.yaml) | train_balanced_plus_reviewed.txt | 기존 균형 목록 1,159 | 96 | 1,255 |
| [data.yaml](data.yaml) | train.txt | 기존 전체 train 16,800 | 96 | 16,896 |

기존 학습 구성에 보정분을 추가해 비교하려면 첫 번째 YAML을 사용한다. 기존 균형 목록의 이미지와 순서를 그대로 유지한 뒤 새 96장을 한 번씩 붙였다. 보정분 편입 후 클래스 비율을 다시 6:2:2로 맞춘 것은 아니므로 새 파일명에 그 비율을 붙이지 않았다. 재가중·반복 샘플링은 하지 않았다.

두 구성 모두 기존 **val 1,050장, test 3,150장**을 공유한다. 전체 후보 풀은 21,096장·101,574상자이고, [class_stats.csv](class_stats.csv)는 두 번째 설정의 전체 후보 풀 통계다. 첫 번째 설정의 실제 학습 표본 수와 구분한다. 추가분은 [additions.csv](additions.csv)에, 기존 자료까지 포함한 출처·분할은 [manifest.csv](manifest.csv)에 있다. 새 원본 96장의 클래스별 상자는 사람 70, 차량 16, 콘 0, 신호등 몸체 49, 보호구역 표지 9개다.

## 파일과 좌표

클래스 순서는 `person`, `car`, `traffic_cone`, `traffic_light`, `school_zone_sign`이다. 원본 640×480에 상하 80픽셀씩 여백을 넣은 640×640 BGR PNG와 대응 YOLO 라벨을 사용한다. 새 주행은 전부 train이고 같은 주행의 인접 화면을 val/test에 넣지 않았다.

새 이미지·라벨은 이 디렉터리의 `images/train`, `labels/train`에 있다. 기존 이미지를 다시 복제하지 않도록 학습 목록은 원래 데이터셋을 상대 경로로 참조하며, val/test 역시 YAML에서 기존 경로를 참조한다. 따라서 **이 디렉터리와 기존 `event_detection_5class_public_school_zone_80_5_15`를 함께 보관**한다. 이 폴더만 복사하면 기존 학습 자료를 찾을 수 없다.

## 12월 1일 실험 당시 학습 설정

12월 1일에는 [finetune_yolo.py](../../../ros2_ws/src/team_07/tools/finetune_yolo.py)의 `DATA_YAML`을 기존 균형 목록에 보정 96장을 추가한 첫 번째 YAML로 연결해 train 1,255장으로 학습했다. 아래 코드는 당시 설정을 보존한 것이다. **12월 2일 현재 기본값은 [수집 통합본](../event_detection_5class_collected_20261202/README.egm.md)의 `data.yaml`로 바뀌었다.**

```python
DATA_YAML = (
    Path(__file__).resolve().parents[4]
    / "datasets/preprocessed/event_detection_5class_autonomous_review_20261201"
    / "data_balanced_plus_reviewed.yaml"
)
```

```bash
.venv-yolo/bin/python ros2_ws/src/team_07/tools/finetune_yolo.py
```

당시 시작 가중치는 기존 SSD의 `yolo26s-FT-v1-bbox-balanced-622/weights/best.pt`이며 optimizer·epoch를 이어받지 않는 새 학습이었다. 결과 기본 폴더는 SSD의 `training_results/yolo26s-FT-v1-autonomous-review-20261201`이었다. 기존 결과와 설정은 보존했다.

현재 학습기의 `read_data()`로 두 YAML의 클래스와 train/val/test 경로를 확인했다. 이후 사용자가 기본 구성으로 500 epoch 학습을 완료했다. best·last의 기존 시험 3,150장 평가는 [4·5클래스 시험 결과](../../../artifacts/yolo_autonomous_review_test_20261201/README.egm.md)에 있다. 이번 시험에서 주행용 가중치는 교체하지 않았다. 보정 내역이나 상자 수 자체를 모델 성능 향상으로 해석하지 않는다.
