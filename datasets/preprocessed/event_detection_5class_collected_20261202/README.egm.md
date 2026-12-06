# 수집 영상의 5클래스 학습 데이터

이 문서는 12월 2일의 공개·시뮬레이션 혼합 실험을 보존한다. 12월 3일 사용자 요청으로 학습 코드의 현재 기본값은 [AVSim 전용 데이터셋](../event_detection_5class_simulation_only_20261203/README.egm.md)과 이 혼합 실험에서 저장한 최신 best.pt로 바뀌었다.

작성: 2026-12-02 21:42:32 KST. 원본 14,291장, 수집 주행 16개를 읽었다. 원본과 기존 출력은 보존한다.

기본 train은 기존 전체 train 16,896장과 신규 3,704장, 합계 **20,600장**이다. 클래스 순서는 person, car, traffic_cone, traffic_light, school_zone_sign다. 기존 val/test 경로는 유지하고 새 수집은 train에만 배정한다. 같은 주행·시드는 val/test에 추가하지 않으며 기존 평가 그룹과 같은 시드, 평가 영상과 동일한 픽셀은 제외한다.

## 라벨의 의미

기존 Codex 보정 라벨을 우선 사용한다. 새 자동 라벨은 저장된 YOLO 예측이며 사람이 전수 검수한 정답이 아니다. 모델이 놓친 물체가 남아 있을 수 있고 학습 후 성능 향상은 별도 시험으로 확인해야 한다.

검출 header·개수가 맞고 모든 상자의 confidence가 0.50 이상이며 짧은 변 3px·긴 변 6px 이상인 양성 프레임을 신규 train으로 사용한다. 낮은 신뢰도 상자만 지워 해당 물체를 배경으로 학습시키지 않고 사진 전체를 검수 대기로 둔다. 자동 검출 0개·결과 미수신 사진에는 배경 정답을 만들지 않는다. 기존 검수로 확인한 음성만 빈 라벨로 학습한다.

원본 BGR uint8을 OpenCV로 640×640에 letterbox하고 라벨도 함께 변환했다. 640×480 원본은 위아래 회색 80px을 넣는다. RGB 변환·텐서 정규화는 YOLO에서 한 번 수행한다. 공통 변환은 원본 픽셀을 유지하며 라벨 역변환 오차 0.001px 이하를 확인했다. 완전히 같은 수집 픽셀은 BLAKE2b로 묶어 새 자료를 중복 편입하지 않는다.

| 처리 상태 | 원본 수 |
|---|---:|
| duplicate_pixel | 88 |
| excluded_prior_review | 2 |
| existing_reviewed_train | 96 |
| pseudo_train | 3704 |
| review_low_confidence | 3768 |
| review_missing_detection | 33 |
| review_tiny_object | 137 |
| review_unlabeled_empty | 6463 |

## 출력과 실행

`images/train`, `labels/train`은 신규 학습 자료다. `images/review`, `labels/review`는 검수 대기 영상과 존재하는 예측 초안이며 학습 목록에 넣지 않는다. 중복 영상은 기존 전처리 파일을 참조한다. `manifest.csv`는 모든 원본의 처리·출처·자동 라벨 여부, `sessions.csv`는 수집 단위, `review_queue.csv`는 보류 사유를 보존한다. `class_stats.csv`는 실제 기본·신규 train 통계다.

`data.yaml`은 자동 라벨 포함 학습용이고 `data_base.yaml`은 새 자동 라벨을 제외한 기존 전체 train 비교용이다. 기존 자료를 복제하지 않으므로 이전 데이터셋과 공개 5클래스 데이터셋도 함께 보관한다.

학습 코드는 `ros2_ws/src/team_07/tools/finetune_yolo.py`다. 기존 실행 명령으로 새 기본 데이터가 적용되며 학습 실행은 사용자에게 맡긴다. 코스 좌표·진행률·미션 배치는 학습 입력으로 넣지 않는다. 새 수집을 반영하려면 준비 코드의 OUTPUT과 학습 코드의 DATA_YAML을 새 버전으로 맞춰 다시 준비한다. 이미 생성된 출력은 덮어쓰지 않는다.

## 12월 2일 학습 설정과 확인 결과

초기 모델은 이전 시험에서 가장 높았던 팀 `models/event_signal_5class.pt`의 m001이다. `RESUME_PATH=None`으로 새 학습을 시작한다. 기본 설정은 500 epoch·batch 32·AdamW·lr0 0.0001이며 기존 값을 유지했다. train 확대에 따라 `CACHE=False`로 RAM 영상 캐시를 껐다. 결과는 SSD의 `training_results/yolo26s-FT-v1-collected-20261202`에 저장하고, 기존 결과가 있으면 새 고유 폴더를 사용한다.

프로젝트 루트에서 실행한다.

```bash
.venv-yolo/bin/python ros2_ws/src/team_07/tools/finetune_yolo.py
```

실제 `.venv-yolo`의 Ultralytics 입력 파서로 train 20,600개의 고유 경로와 전체 이미지·라벨의 존재를 확인했다. val 1,050장·test 3,150장의 기존 경로와 개수, 실제 5클래스 대표 사진의 원본 픽셀·80px 패딩, m001의 CPU 로드와 클래스 순서 일치를 확인했다. 기존 이미지가 과거 데이터셋으로 연결된 심볼릭 링크인 경우에도 5클래스 라벨 폴더를 유지한다. 준비 과정의 모든 생성 라벨은 좌표 역변환 오차 0.001px 이하를 확인했다. 신규 자동 라벨은 합계 7,000상자다.

이 확인은 라벨 전수 검수나 학습 후 F1 향상 측정과 구분한다. 모델 학습·추가 추론·시뮬레이터 실행·주행용 가중치 교체는 수행하지 않았다. [실제 입력 확인](../../../artifacts/collected_train_preparation_20261202/validation.txt) · [전처리 로그](../../../artifacts/collected_train_preparation_20261202/preprocess.log) · [시각 확인한 대표 사진 목록](../../../artifacts/collected_train_preparation_20261202/visual_samples.csv)
