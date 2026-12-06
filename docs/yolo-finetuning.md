# main/sub 공통 YOLO 파인튜닝

2026-11-30의 [YOLO 검출 문제 진단과 학습 완료 후 진행 계획](yolo-detection-review-and-next-steps.md)에 최신 5클래스 시험, 크기별 누락, 과적합, 카메라·차량 좌표 정합과 후속 통합 순서를 정리했다. 대화의 50 m와 총 10픽셀은 예시이며 검출 문턱으로 확정한 값이 아니다. 학습 완료 뒤에는 관측 가능한 대상과 실제 모델 실패를 나눠 평가한다.

## 다음 5클래스 학습

main/M3 신호와 sub 장애물·보호구역을 위한 라벨은 ID 순서대로 `person`, `car`, `traffic_cone`, `traffic_light`, `school_zone_sign`이다. 보호구역 시작·해제 표지는 ID 4로 합친다. 차량 신호등의 점등색은 선택한 상자 안에서 OpenCV로 읽는다. 횡단보도와 붉은 보호구역 노면도 OpenCV 처리 범위에 둔다. [신호 판독 방법](../ros2_ws/src/team_07/models/README.egm.md)

기준 데이터셋은 `event_detection_5class_public_school_zone_80_5_15`다. 원본 train/val/test 이미지는 16,800/1,050/3,150장으로 전체 21,000장의 80/5/15다. ID 4의 원본 상자는 622/17/531개다. 진입 위치에는 빨간 원 안의 10과 노란 판의 ‘어린이 / 보호구역’ 두 줄이 보인다. 끝 위치에는 노란 판에 ‘어린이 / 보호구역 / 해제’ 세 줄이 있다. [최종 데이터 구성](../datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15/README.egm.md) · [클래스별 이미지·상자 비율](../datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15/class_stats.csv)

기존 v2의 17,820장에 저속 촬영의 새 고유 사진 3,080장과 공개 배경 합성 80장, 실제 검증·시험 사진 20장을 더했다. 일곱 판 5,007장의 전수 라벨은 보관하고 그중 새 train 2,464장, val 154장, test 462장을 선택했다. 이전 v2와 겹치는 test 9장은 같은 이름과 분할에서 검수한 라벨을 적용했다. 학습 부분집합에는 저속 train의 표지가 있는 319장과 337개 상자를 모두 포함한다. 역광·반사·그늘 등의 조명 조건과 프레임 구간을 고려한 선택 결과는 원본별로 기록했다. [5,007장 보관본과 검수 상태](../datasets/preprocessed/avsim_low_speed_lighting_v1_640/README.egm.md) · [선택 기록](../datasets/prepared/public_school_zone_v1/selection.csv)

공개 도로 배경 8곳에 실제 AVSim 진입판·해제판을 합성한 80장은 train에 넣었다. 배경과 판재 원본의 촬영 그룹도 train에 속한다. 실제 검증 5장과 시험 15장은 각각 해당 분할의 주행에서 촬영한 미사용 사진이다. 이미지 수의 80/5/15와 클래스별 상자 비율은 각각 통계에 적었다. 검증의 표지 상자 17개는 제한된 표본이므로 학습 후 클래스별 성능과 실제 AVSim 주행 결과를 함께 확인한다. [공개 배경·합성 출처](../datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15/public_school_composites.csv) · [실제 검증·시험 자료](../datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15/public_school_holdouts.csv)

### 상자 수를 맞춘 다음 학습 train

2026-11-30에 C: SSD의 원본 train 이미지 16,800장에 대응하는 라벨을 직접 읽었다. 최소 상자 수는 `school_zone_sign`의 622개다. 표지 상자를 전부 쓰려면 표지가 있는 604장을 골라야 한다. 이 604장의 다른 클래스에 사람 316개, 차 44개, 콘 5개, 신호기 184개가 붙어 있었다. 출처를 돌아가며 촬영 그룹과 조명 조합을 번갈아 선택해 목표 수를 채우는 양성 이미지 375장을 더했다. 선택 순서는 고정 시드 7을 사용했다. 영상 하나를 고를 때 원본 라벨 파일 전체를 사용한다. [원본과 선택 목록의 통계](../artifacts/yolo_train_bbox_balance_20261130/train_distribution.tsv)

| 클래스 | 원본 train 상자 | 균형 train 상자 | 균형 train에서 해당 클래스가 있는 이미지 |
|---|---:|---:|---:|
| `person` | 17,223 | 622 | 284 |
| `car` | 34,198 | 622 | 137 |
| `traffic_cone` | 5,068 | 622 | 165 |
| `traffic_light` | 22,631 | 622 | 181 |
| `school_zone_sign` | 622 | 622 | 604 |

원본에는 빈 라벨 3,365장이 있다. 양성 이미지 979장에 전 5클래스가 검수 대상이었던 AVSim 빈 라벨 180장을 더해 균형 train을 총 1,159장으로 구성했다. 부분 주석에만 근거한 빈 라벨은 3,185장이다. 이 가운데 횡단보도 전용 주석으로 빈 라벨이 된 CeyMo 표본 두 장에서는 차량이 보였다. 선택한 신호기 표본에도 기존 부분 라벨로 인한 차량 누락 사례가 있다. 대표 표본은 클래스별 2장, 역광·옆광 각 1장, 검수된 빈 라벨 2장, 제외한 CeyMo 2장을 원본 영상의 실제 라벨과 대조했다. 차량 표본 두 장은 같은 공개 배경을 서로 다르게 자른 합성 자료였다. [대표 영상](../artifacts/yolo_train_bbox_balance_20261130/sample_boxes.jpg) · [표본 이미지·라벨 경로](../artifacts/yolo_train_bbox_balance_20261130/sample_frames.tsv)

양성 상자가 있는 17개 출처를 포함했고, 원본의 5,382개 촬영 그룹에서 280개를 선택했다. 조명 기록이 있는 영상은 2,464장에서 543장으로 줄었다. 균형 train에는 역광 397장, 긴 그림자 440장, 옆광 1장이 있으며 한 영상에 조명 항목이 여럿 붙을 수 있다. 640×640 입력에서 상자의 짧은 변을 8·16픽셀 구간으로 집계했다. 사람의 8픽셀 미만 상자는 27.3%에서 50.5%로 늘었고 신호기의 16픽셀 이상 상자는 10.3%에서 29.9%로 늘었다. 이 구간은 분포 비교용이며 신호색 판독에 사용하는 기존 크기 조건은 별도로 정의한다. [출처·그룹·조명·크기 분포](../artifacts/yolo_train_bbox_balance_20261130/train_distribution.tsv)

새 학습의 기본 설정은 C: SSD의 `data_bbox_balanced_622.yaml`이다. 이 YAML은 `train_bbox_balanced_622.txt`의 1,159장을 읽고 검증 1,050장과 시험 3,150장은 기존 경로를 참조한다. 설치된 YOLODataset과 팀의 라벨 처리로 train 전수의 이미지 경로, 빈 라벨 180장과 클래스별 622개를 확인했다. 대표 SSD 이미지의 640×640 디코딩도 확인했다. [데이터 YAML](../datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15/data_bbox_balanced_622.yaml) · [train 목록](../datasets/preprocessed/event_detection_5class_public_school_zone_80_5_15/train_bbox_balanced_622.txt)

이전 균형 학습의 시작 가중치는 SSD의 `/mnt/c/Users/polra/Downloads/yolo26s-FT-v1-history/weights/last.pt`였으며 저장된 `epoch=291`과 결과표의 292번째 epoch를 대조했다. 현재 사용자가 지정한 시작 가중치는 `SSD_ROOT/training_results/yolo26s-FT-v1-bbox-balanced-622/weights/best.pt`다. `RESUME_PATH=None`인 새 학습은 이 가중치에서 시작하고 optimizer와 epoch는 새로 초기화한다. 새 학습의 최대 epoch, 입력 크기, optimizer, 학습률 스케줄, 손실 가중치, 증강, AMP와 검증 옵션은 학습 코드 상단의 상수와 `TRAIN_HYPERPARAMETERS`에서 정한다. 균형 train은 목록을 전부 읽도록 train `fraction=1.0`과 `classes=None`을 사용한다. `fraction`에 목록을 넣으면 train, val, test 순서다. 이어 학습은 체크포인트에 저장된 실행 이름이 해당 가중치의 결과 폴더명과 일치하고 데이터 YAML이 현재 설정과 같을 때 하이퍼파라미터와 optimizer 상태를 복원한다. `BATCH_SIZE`, `GPU_DEVICE`, `WORKERS`, `CACHE`, `EARLY_STOPPING_PATIENCE`는 두 실행에 적용한다. 조기 종료 대기 횟수가 양수이면 mAP50–95가 해당 epoch 동안 개선되지 않을 때 조기 종료하며, 현재 사용자 설정인 0은 조기 종료를 끈다. 사용자는 프로젝트 루트에서 다음 명령으로 실행한다. [SSD 자료 준비](windows-ssd-next-steps.md) · [학습 코드](../ros2_ws/src/team_07/tools/finetune_yolo.py) · [Ultralytics 학습 옵션](https://docs.ultralytics.com/modes/train/#train-settings)

```bash
.venv-yolo/bin/python -u ros2_ws/src/team_07/tools/finetune_yolo.py
```

`SSD_ROOT`는 `/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows`다. 균형 학습 결과와 best·last 가중치는 그 아래 `training_results/yolo26s-FT-v1-bbox-balanced-622/`가 비어 있으면 그곳에 저장한다. 이미 결과가 있으면 폴더를 옮기지 않고 `training_results/yolo26s-FT-v1-bbox-balanced-622-YYYYMMDD-HHMMSS-고유값/`을 새로 만든다. 기존 결과와 그 안의 시작 가중치 경로는 유지한다. 이어 학습은 체크포인트가 있는 기존 결과 폴더를 계속 사용한다. 새 결과에는 ID 순서의 `classes.txt`를 적고, 학습을 마치면 `weights/best.pt`를 SSD의 `models/event_signal_5class.pt`에 복사한다. Ultralytics·Matplotlib·PyTorch 캐시는 `SSD_ROOT/.cache/`를 사용한다. 일반 임시 파일과 데이터 로더의 프로세스 통신 소켓은 `/tmp`에 둔다. 긴 SSD 경로에서는 소켓 경로가 114바이트가 되어 `AF_UNIX path too long`이 발생하므로, 코드에서 `TMPDIR`와 Python `tempfile.tempdir`를 `/tmp`로 지정한다. 이미지·가중치·학습 결과의 SSD 경로는 유지한다. 학습 중 팀 패키지의 모델 파일을 자동으로 교체하지 않는다.

최초 5클래스 변환에서는 횡단보도 상자를 제거해 다른 주석이 없는 사진 838장이 새로 빈 라벨이 됐다(train 610, val 0, test 228). 같은 이미지에 원래 누락된 승용차·사람 상자가 있다면 이 변환으로 복원되지 않는다. 당시 보호구역 표지의 학습 상자는 7개였다. [이전 변환 매니페스트](../datasets/preprocessed/event_detection_5class_school_zone_sign_80_5_15/manifest.csv) · [표지 원본 재투영 확인](../artifacts/yolo_5class_sign_preprocessing.csv)

## 이전 학습과 설계 기록

준비한 OpenCV 전처리 이미지로 인식 모델을 학습하기 전에 main/sub 전체에 필요한 출력과 라벨을 정한다. 기존 YOLO26s 4클래스 구성은 초기 객체 검출용이다. main/sub는 구현 순서이며, 검출·영역 분할의 모델 구성은 필요한 출력과 VRAM 조건에 맞춰 결정한다.

**학습 실행은 사용자가 담당한다.** 2026-11-17 사용자 요청에 따라 Codex가 시작한 학습은 1 epoch를 완료하고 2번째 epoch 도중 중단했다. 학습 프로세스와 데이터 로더 종료를 확인했다. 아래 4클래스는 기존에 준비한 자료를 사용한 초기 구성으로, 과제의 최종 클래스 수가 확정됐다는 뜻은 아니다. 클래스 구성 설명·결정 후 사용자가 실행하며 Codex는 자동으로 재개하지 않는다.

**이후 사용자 학습 완료:** 사용자가 `yolo26s-4class-FT`를 100 epoch·batch 16 설정으로 실행했고, 현재 기록은 33 epoch에서 종료된 학습 결과다. `training_results/yolo26s-4class-FT/weights/best.pt`로 docs 원본 이미지 9장을 테스트했다. [새 테스트 결과](../ros2_ws/src/team_07/detection_results/yolo26s-4class-FT-events/README.md)에서 콘 5개 검출, 앞차·빨간 신호·보행자 일부 누락, 나무의 사람 오검출을 확인했다. 아래 중단 학습의 설정·경로는 당시 기록이며 현재 완료된 실행과 구분한다.

| 구분 | 이번 모델과의 연결 | 이후 구현 |
|---|---|---|
| main/M2 차로 유지 | 기존 OpenCV 차선점에서 진행·주의 영역을 구성할 계획 | 원본 영상 좌표의 영역과 유효성을 sub 판단에 전달 |
| main/M3 신호·정지선 | `traffic_light` 상자는 현재 OpenCV가 찾는 진행 방향 신호의 위치와 비교할 후보 | 신호 색과 정지선 거리로 감속·정지·출발 판단 |
| sub/장애물 대응 | 같은 검출기의 `person`, `car`, `traffic_cone` 결과를 사용 | 연속 영상에서 영역 진입·이탈을 추적하고 전방 초음파와 함께 위험 판단 |

이전 4클래스 학습에서는 보호구역 시작·해제 표지를 다루지 않았다. `traffic_light`는 신호등 위치를 나타내는 상자다. 신호 색·정지선은 별도의 영상 처리에서 확인한다.

## 2026-11-23 v5 손실 정체 진단

main/M3의 신호등과 sub의 사람·차량·콘을 검출하는 네 클래스의 비교 기준으로 **v4의 98번째 epoch에서 저장된 `best.pt`**를 권한다. 같은 검증 영상 3,086장에서 이 가중치의 mAP50–95는 **0.64434**, macro F1은 **0.831594**로 기존 F1 목표 0.82를 넘었다. v5는 이 가중치에서 새 AdamW 학습을 시작했다. 141 epoch까지 v5의 mAP50–95 최고점은 4번째 epoch의 **0.62611**이고, 그때 저장된 `best.pt`의 macro F1은 **0.825126**이었다. mAP50–95는 정답과 검출 상자가 겹치는 기준을 0.50부터 0.95까지 바꿔 계산한 평균 정밀도다. [v4 결과](../training_results/yolo26s-4class-FT-v4/results.csv) · [v4 가중치](../training_results/yolo26s-4class-FT-v4/weights/best.pt) · [v5 결과](../training_results/yolo26s-4class-FT-v5/results.csv)

| v5 구간 평균 | 학습 상자 손실 | 학습 분류 손실 | 검증 상자 손실 | 검증 분류 손실 | 검증 recall | 검증 mAP50–95 |
|---|---:|---:|---:|---:|---:|---:|
| 6–15 epoch | 0.90112 | 0.35074 | 1.30355 | 1.23545 | 0.75314 | 0.61533 |
| 132–141 epoch | 0.86681 | 0.31672 | 1.29355 | 1.29477 | 0.72031 | 0.59632 |

학습 영상에서는 상자와 분류 손실이 모두 줄었다. 검증 영상에서는 상자 손실이 조금 줄었지만 분류 손실이 커졌고, 정답으로 표시된 대상 중 찾아낸 비율(recall)도 떨어졌다. 학습을 반복할수록 학습 영상에 더 잘 맞고 검증 성능은 떨어지는 과적합 양상이다. 현재 검증 기준이면 v5는 여기서 마쳐도 된다. 그대로 진행하면 4번째 epoch의 최고점이 유지되는 조건에서 `patience=150`에 따라 154번째 epoch에 자동 종료된다. [v5 실행 설정](../training_results/yolo26s-4class-FT-v5/args.yaml) · [Ultralytics 조기 종료 설정](https://docs.ultralytics.com/modes/train/#train-settings)

**우선 검수할 라벨은 S²TLD의 사람과 차량이다.** 검증 차량 상자 2,189개 중 1,331개가 이 출처에서 자동 생성됐다. 실제로 11시 42분 36초 원본에는 화면 오른쪽에 오토바이 운전자가 보이는데, 학습기가 읽는 검증 TXT에는 신호등 한 줄만 있다. 이 사람을 정확히 찾아도 평가에서는 오검출로 집계될 수 있다. 한 장에서 확인한 누락만으로 전체 하락의 원인이나 가장 취약한 클래스를 특정할 수는 없다. 사람·차량 정답을 검수한 공통 검증 영상에서 v4와 후보의 클래스별 정밀도·재현율을 다시 비교한다. 검수한 영상은 검증 분할에 둔다. [검증 원본](<../datasets/public/traffic_lights/s2tld/1080x1920/S2TLD（1080x1920）/JPEGImages/2020-03-30 11_42_36.588875243.jpg>) · [검증 라벨](<../datasets/preprocessed/detection/labels/val/s2tld_1080_2020-03-30__2020-03-30 11_42_36.588875243.txt>) · [라벨 출처](../datasets/prepared/detection/README.md)

**다음 학습에서 비교할 설정은 `warmup_bias_lr=0.1 → 0.0` 하나다.** v5에서는 모델의 편향(bias)이 기본 학습률 `0.0005`의 200배인 `0.1`에서 갱신을 시작했고, 첫 epoch 끝에도 편향의 학습률(`lr/pg2`)이 `0.0504482`였다. 이미 학습된 v4 가중치에서 시작할 때 이 큰 초기 갱신이 검증 성능 저하에 기여했는지 확인하는 실험이다. 사용자가 실행할 때는 팀 학습 코드의 `model.train()`에 `warmup_bias_lr=0.0`을 지정한다. 시작 가중치는 v4 `best.pt`, `RESUME_PATH=None`, 시드는 v5의 실제 값 `1957229982`, 결과 폴더는 새 이름으로 둔다. AdamW, 기본 학습률, warmup 2 epoch, batch 32, 입력 640, 증강 및 1,000 epoch 기준의 학습률 스케줄은 v5와 맞춘다. 첫 10 epoch의 최고 mAP50–95를 같은 구간 v5 값 0.62611과 비교한다. 현재 검증셋에서 가중치 교체의 기준은 v4의 0.64434다. 검증 라벨을 고친 경우에는 같은 검수본에서 v4도 다시 평가한다. [팀 학습 코드](../ros2_ws/src/team_07/tools/finetune_yolo.py) · [Ultralytics warmup 설정](https://docs.ultralytics.com/modes/train/#train-settings)

## 2026-11-23 주행용 검출과 추적 검토

2026-11-23 기준 예시 사진의 `predict_frame()`은 첫 FT의 `best.pt`로 검출한다. 저장소에는 같은 4클래스의 v4와 v5 가중치도 있고, v5 학습 설정의 초기값은 v4의 `best.pt`다. `drive.launch.py`가 실행하는 주행 노드는 아직 YOLO를 호출하지 않는다. 비교에 쓴 가중치 경로, Ultralytics 버전(팀 환경 8.4.208), 입력 크기와 신뢰도 기준을 검출 결과에 함께 적는다. [예시 검출 도구](../ros2_ws/src/team_07/tools/detect_event_examples.py) · [v4 학습 기록](../training_results/yolo26s-4class-FT-v4/README.md) · [v5 설정](../training_results/yolo26s-4class-FT-v5/args.yaml) · [의존성 버전](../ros2_ws/src/team_07/requirements.txt)

1. 저장한 Unity 원본에서 사람·차량·콘의 누락과 오검출을 확인해 주행용 가중치를 고른다. 특히 기존에 놓친 앞차·뒤쪽 보행자와 나무 배경을 대조한다. 콘은 이미 `traffic_cone` 클래스가 있으므로 실제로 보이는 콘을 얼마나 찾는지가 확인 대상이다.
2. 같은 주행의 연속 프레임에는 `model.track(persist=True)`를 후보로 사용한다. 각 프레임의 촬영 시각, 종류·신뢰도·ID와 원본 좌표의 상자를 영역 판단에 전달한다. 가려졌다가 다시 보일 때의 ID 변경과 누락을 확인하고, 다른 주행으로 넘어가면 이력을 새로 시작한다. [Ultralytics 추적 문서](https://docs.ultralytics.com/modes/track/)
3. 정지 사진은 검출과 영역 겹침을 확인하는 데 쓰고, 시간 순서가 있는 영상은 접근·진입·이탈 판단을 확인하는 데 쓴다. Unity 동시 추론에서 YOLO의 VRAM 4 GB 이하 조건과 처리 지연을 확인한 뒤 제어에 연결한다. [원본 좌표와 전처리](image-preprocessing.md#차선-영역과-객체-상자의-좌표) · [main/sub 판단과 제어 계획](2026-11-23_프로젝트_중간정리.md#6-남은-작업)

## 초기 main/sub 라벨 검토

아래 내용은 안내서 4~6절과 docs 원본 이미지를 바탕으로 `data.yaml`과 실제 라벨 번호를 변경하기 전에 검토했던 후보들이다. 이름과 클래스 수는 팀에서 정한다.

### main: 차로 유지부터 연결

고정 코스는 교차로에서 어느 길로 갈지를 정한다. 차로 유지는 그 길 안에서 차량을 우리 진행 방향의 오른쪽 차로 중앙에 맞추는 제어다. **차도 전체의 중앙을 따라가면 중앙선이나 반대 차로로 향할 수 있다.**

권하는 흐름은 `카메라 → OpenCV 전처리 → 차로 영역·경계 인식 → 차로 중앙의 목표점 계산 → 조향 보정 → Ackermann 명령`이다. 고정 코스는 갈림길의 목표 방향을 지정하고, `/odom`·IMU는 이동량·방향 정보를 보조한다. 최신 `/odom`은 정답 위치가 아닌 휠 오도메트리이므로 오차가 쌓이며, IMU의 방향 정보만으로 위치 오차가 모두 없어지는 것도 아니다.

설명용으로 640픽셀 영상의 같은 높이에서 왼쪽 경계가 x=220, 오른쪽 경계가 x=500이라면 중앙은 x=360이다. 카메라 중심 x=320보다 오른쪽에 목표가 있으므로 오른쪽 조향이 필요하다. 실제 구현에서는 여러 위치의 경계로 곡선과 진행 방향도 추정하고, 카메라 기하를 반영해 목표점을 정한다. 한 줄의 평균만 고정해서 모든 곡선을 도는 방식은 아니다. ROS 조향 명령에서는 오른쪽이 음수다.

| 필요한 출력·라벨 후보 | 용도 | 현재 자료와의 차이 |
|---|---|---|
| `ego_lane_area` | 현재 진행 차로의 영역에서 중앙 경로를 얻기 | 현재 `road`는 차도 전체다. KITTI 원본의 자차로 마스크 95장은 활용을 검토할 수 있으나 아직 이 클래스로 변환하지 않았다 |
| `lane_marking` | 중앙선·차선 표시의 모양을 찾고 좌우 경계 구성 | CamVid 원본에 차선 표시 범주가 있다. 현재 준비본은 `Road`만 추출했으므로 추가 변환·정의 확인이 필요하다 |
| `road`, `sidewalk` | 차도 가장자리와 인도를 구분하고 경계 보조 | 일반 도로 준비본만 있다. CamVid의 `Sidewalk` 원본 픽셀 라벨은 활용 가능하다 |
| `stop_line` | 신호에 따라 어디에서 멈출지 판단 | 현재 학습 라벨에 없다. 차선·횡단보도 흰 줄과 구분해 주석해야 한다 |
| 신호등의 빨강·노랑·초록 상태 | 정지·통과 판단 입력 | 현재 `traffic_light` 하나로 합쳐졌다. 원본 S²TLD XML에는 상태가 남아 있다 |

좌우 경계와 중앙 경로는 영역·차선 표시에서 계산할 수 있는 출력이다. 이들을 모두 별개의 객체 상자 클래스로 넣어야 한다는 뜻은 아니다. 신호등 상태를 YOLO 검출 클래스에 포함한다면 `traffic_light_red`, `traffic_light_yellow`, `traffic_light_green`으로 기존 일반 신호등 클래스를 대체하는 방안을 권한다. 같은 신호등에 일반 클래스와 색 클래스를 겹쳐 두 번 주석하지 않는다. 원본 `off`와 `wait_on`을 임의로 초록·노랑으로 치환하지 않으며, 읽히지 않는 상태는 판단 단계에서 불명으로 다룬다.

현재 `yolo26s.pt`는 객체 상자를 출력하는 검출 모델이다. 차로 모양을 모델에서 얻으려면 영역 분할 등의 출력이 필요하다. [YOLO 분할 모델](https://docs.ultralytics.com/tasks/segment/)은 마스크와 상자를 함께 출력하지만, 각 대상에 해당하는 마스크 라벨이 필요하다. 기존 상자 라벨과 도로 다각형을 같은 학습 파일에 그대로 섞을 수는 없다. [공식 분할 라벨 형식](https://docs.ultralytics.com/datasets/segment/)을 기준으로 모델·데이터 구성을 정해야 한다.

### sub: 이벤트에 필요한 대상과 상태

| 추가·유지할 라벨 | 적용할 상황 | 판단에 추가할 정보 |
|---|---|---|
| `person` 유지 | 보행자 5종 전체 | 우리 차로 안팎, 횡단 방향, 시간에 따른 위치 변화. 작은 사람·부분 가림 예시도 같은 클래스에 포함 |
| `car` 유지 | 끼어드는 차, 정차 차량, 아이를 가리는 주차 차량 | 우리 차로와 겹치는지, 접근·정지·재출발 여부 |
| `traffic_cone` 유지 | 정차 차량·공사 콘 미션 | 콘 배치와 차로 차단 여부, 제거됐는지 |
| `crosswalk` 추가 | 신호 횡단보도와 신호 없는 횡단보도 | 보행자가 횡단보도 안에 있는지, 신호 유무·상태와의 관계. main에서도 사용 |
| `school_zone_start_sign` 추가 | 보호구역 진입 | 시작 표지 관측 후 구역 안 상태 유지 |
| `school_zone_end_sign` 추가 | 보호구역 해제 | 해제 표지 관측 후 구역 상태 종료 |
| `school_zone_road` 추가 검토 | 붉은 보호구역 노면 | 표지 인식을 보조하는 영역 정보. 빨간 픽셀의 끝을 구역 해제로 단정하지 않음 |
| `sidewalk` 공통 사용 | 서 있는 사람, 늘어난 인도 보행자 | 사람의 발 위치·이동 방향과 도로 경계를 함께 판단 |

정지선·횡단보도는 먼저 상자로 후보 위치를 찾을 수 있지만, 실제 정지 위치나 포함 여부를 계산하려면 경계 정보가 필요하다. 차선·차로·인도·붉은 노면은 모양이 중요하므로 마스크·다각형 라벨을 우선 고려한다.

| sub 미션 8종 | 사용할 시각 정보 | 객체 클래스 외에 필요한 판단 |
|---|---|---|
| 늦게 건너는 사람 | 사람, 횡단보도, 신호 상태 | 초록 이후 보행자가 진입하고 빠져나가는 과정 |
| 무단횡단 | 사람, 차로·도로 경계 | 횡단보도 밖에서 우리 차로로 진입하는 움직임 |
| 신호 없는 횡단보도 | 사람, 횡단보도 | 횡단 중인 사람의 위치와 통과 완료 |
| 가려진 아이 | 사람, 차량, 차로 경계 | 차량에 가렸다가 나타나는 사람. 보이지 않는 사람의 상자를 추측해 만들지 않음 |
| 서 있기만 하는 사람 | 사람, 인도·연석 경계 | 차로 밖에서 기다리고 있는지, 이후 진입하는지 |
| 끼어드는 차 | 차량, 차로 경계 | 진입·추종·정지·재출발 상태 변화 |
| 정차 차량·공사 콘 | 차량 또는 콘, 차로 경계 | 차로를 막는지, 정지 후 장애물이 제거됐는지 |
| 어린이보호구역 | 시작·해제 표지, 붉은 노면 | 시작부터 해제까지 감속 상태 유지 |

`jaywalker`, `standing_person`, `stopped_car`, `cut_in_car`처럼 행동·관계를 객체 종류로 먼저 나누지 않는다. 같은 사람이나 차의 상태가 바뀔 때 클래스가 바뀌어야 하는 문제가 생기고 단일 사진만으로 구분하기 어려운 경우도 있다. [객체 추적](https://docs.ultralytics.com/modes/track/)으로 프레임 사이 동일 대상을 연결한 뒤 차량 자신의 이동과 도로상의 위치를 함께 해석한다. 추적 ID 자체가 보행자의 의도나 미션 이름을 알려주는 것은 아니다. 낮은 해·긴 그림자는 학습·평가 조건이며 객체 클래스가 아니다. pose의 관절 좌표도 새 객체 종류와 구분한다.

### 데이터에서 먼저 보완할 부분

1. **main 차로 유지:** 일반 `road`와 우리 진행 차로를 구분하는 주석 기준부터 정한다. 원본 CamVid 차선 표시·인도와 KITTI 자차로 라벨의 활용 범위를 확인한다.
2. **main 신호와 정지:** S²TLD 상태 라벨을 복구할 수 있지만 상자 범위·신호 형태를 과제 이미지와 맞춰야 한다. docs에는 진행 방향 외의 신호도 함께 보이므로 어떤 신호가 우리 차로에 해당하는지 판단이 추가로 필요하다.
3. **main/sub 공통:** 정지선·횡단보도 라벨은 현재 준비본에 없으므로 새로 확보하거나 주석한다. 새 이름만 `data.yaml`에 추가하면 기존 이미지 속 해당 대상이 라벨 없이 배경으로 취급될 수 있다.
4. **sub 보호구역:** 일반 보호구역 안내판을 시작·해제 표지로 바꾸지 않는다. docs의 시작 표지와 소수 노면 초안은 참고 자료이고, 해제 표지 예시는 부족하다.

상자 검출만을 위한 후보를 세면 사람·차량·콘 3개, 신호 상태 3개, 정지선·횡단보도 2개, 보호구역 시작·해제 2개로 **10개 후보**다. 이는 차로·노면의 영역 라벨까지 포함한 최종 클래스 수가 아니며 아직 확정·변환하지 않았다. 먼저 main의 차로 인식 출력과 주석 방식을 정하고 객체 라벨 확장을 이어간다. 학습 실행은 사용자가 담당한다.

## 중단한 4클래스 학습 자료

[전처리 검출 설정](../datasets/preprocessed/detection/data.yaml)의 클래스와 분할을 유지한다. 사람·차량 자료를 빼지 않고 새 콘 클래스와 함께 학습한다. 이는 기존 인식 능력을 함께 학습할 예시를 제공한다는 뜻이며 모든 클래스의 가중치가 같은 비중이 된다는 뜻은 아니다.

| 분할 | 이미지 | 사람 상자 | 차량 상자 | 콘 상자 | 신호등 상자 |
|---|---:|---:|---:|---:|---:|
| train | 8,032 | 5,968 | 11,602 | 1,552 | 11,723 |
| val | 3,086 | 3,255 | 2,189 | 173 | 891 |
| test | 786 | 158 | 2,304 | 59 | 1,563 |

train은 가중치 학습, val은 학습 중 추이와 최적 체크포인트 선택에 사용한다. test는 가중치 갱신과 최적 체크포인트 선택에 넣지 않는다. val/test에는 자동 라벨이 포함되므로 점수는 임시 평가 지표다. 특히 test는 S²TLD 746장과 TraCon 40장으로, 전체 과제 환경을 대표하는 자료가 아니다. docs 이미지는 학습에 넣지 않는다.

## 중단한 첫 학습 설정

설정은 [finetune_yolo.py](../ros2_ws/src/team_07/tools/finetune_yolo.py) 내부에 있다.

| 항목 | 값 | 의미 |
|---|---|---|
| 초기 가중치 | 기존 `models/yolo26s.pt` | 사전학습된 특징에서 시작 |
| 입력 크기 | 640×640 | 완료한 OpenCV 전처리본 사용 |
| epoch | 최대 20 | train 자료를 최대 20회 학습 |
| patience | 5 | val 성능이 개선되지 않는 epoch가 이어지면 조기 종료 |
| batch | 4 | 한 번에 네 장을 GPU로 처리 |
| 정밀도 | BF16 혼합 정밀도 | RTX 4050에서 학습 계산·메모리 부담 절감 |
| optimizer | AdamW | 손실에 따라 가중치를 갱신하는 방식 |
| 초기 학습률 | 0.001 | 한 번의 가중치 갱신 크기를 조절 |
| 최종 학습률 비율 | 0.1 | 마지막 학습률은 초기값의 10% |
| warmup | 2 epoch | 시작 구간에서 학습률을 점진적으로 조절 |
| freeze | 0 | 특정 계층을 고정하지 않고 모델 전체 파인튜닝 |
| 이미지 캐시 | 사용하지 않음 | 전체 이미지 복사본을 RAM·디스크에 추가하지 않음 |
| 저장 | best·last 체크포인트와 CSV·YAML | 매 epoch별 가중치 파일 누적은 끔 |

학습 증강은 train에만 적용한다. 색상 종류를 바꾸는 hue 증강은 0, 채도 0.2, 밝기 0.3으로 두고, 좌우 반전 0.5·mosaic 0.3을 사용한다. 마지막 5 epoch에는 mosaic을 끈다. 상하 반전·원근 왜곡·MixUp·CutMix는 사용하지 않는다. 이 값들은 첫 학습 설정이며 최적값을 찾았다는 뜻은 아니다.

사전학습 모델의 `traffic light`와 데이터의 `traffic_light`를 같은 이름으로 맞춰 클래스별 출력 가중치를 이어받는다. 변경은 불러온 모델의 메모리에서만 수행하며 원본 가중치 파일을 수정하지 않는다. 실행 로그에서 기존 클래스 3개가 새 4클래스 출력으로 대응됐음을 확인했다.

사전학습 가중치 사용·학습률·조기 종료의 근거는 [Ultralytics 파인튜닝 안내](https://docs.ultralytics.com/guides/finetuning-guide), BF16과 배치 설정은 [학습 문서](https://docs.ultralytics.com/modes/train)를 참고했다. 설치된 8.4.208 코드에서 지원하는 설정을 확인해 사용했다.

## Validation F1-score 기록

`finetune_yolo.py`는 매 validation에서 `metrics/F1(B)`를 추가한다. 클래스별 `F1 = 2 × precision × recall / (precision + recall)`을 계산한 라이브러리 값을 재사용해, 정답이 있는 클래스들의 평균인 **macro F1**을 기록한다. IoU 0.50에서 기존 precision·recall과 같은 신뢰도 지점의 값이며, 전체 평균 precision·recall의 조화평균과는 다르다.

이 신뢰도는 라이브러리가 평균 F1 곡선을 기준으로 선택하는 공통 값이다. docs 추론에서 사용한 confidence 0.25에 고정해 계산한 F1을 뜻하지 않는다.

값은 epoch별 `results.csv`, 체크포인트의 학습 지표, 최종 README에 저장하고 콘솔에도 표시한다. best 모델 선택과 조기 종료의 기존 기준은 바꾸지 않는다. F1 열이 없는 이전 CSV로 이어 학습할 경우 새 열을 추가하되, 이미 지난 epoch의 F1은 계산 근거가 없으므로 공란으로 남긴다. 실행 중인 프로세스에는 코드 변경이 즉시 반영되지 않으며 사용자의 다음 실행부터 적용한다.

## 2026-11-20 v3의 macro F1과 학습 속도

main/M3는 매 주행에서 신호등을 찾아야 하고, sub는 무작위 미션의 사람·차량·콘을 찾아야 한다. 이 네 클래스의 상자 검출을 같은 모델로 평가한다. v3은 **이미 같은 4개 클래스를 학습한 v2의 `best.pt`**를 초기값으로 사용해 새 AdamW 학습을 시작했다. train은 8,032장, val은 3,086장이고 입력은 640, batch는 8, 초기 학습률은 0.001, 정밀도는 BF16이었다. [v3 학습 설정](../training_results/yolo26s-4class-FT-v3/args.yaml)

| v3 validation | Epoch | Macro F1 | Precision | Recall | mAP50–95 |
|---|---:|---:|---:|---:|---:|
| `best.pt`에 저장된 값 | 21 | 0.808555 | 0.87668 | 0.75310 | **0.62609** |
| CSV에서 F1이 가장 높은 시점 | 20 | **0.816307** | 0.88471 | 0.75895 | 0.62101 |
| 마지막 | 31 | 0.801122 | 0.89811 | 0.72482 | 0.62089 |

`best.pt`에 저장된 `fitness`는 0.62609로, mAP50–95가 가장 높았던 21 epoch와 일치한다. 목표 0.82까지의 차이는 이 가중치 기준 0.011445, F1 최고 epoch 기준 0.003693이다. 현재 가중치 폴더에는 `best.pt`와 `last.pt`만 있어 20 epoch의 수치는 기록으로만 남아 있다. 21→31 epoch 동안 train 분류 손실은 0.48002에서 0.45776으로 낮아졌지만 recall은 0.75310에서 0.72482로 내려갔다. 학습 횟수를 늘리는 것만으로 해결된다는 근거는 약하다. [v3 가중치](../training_results/yolo26s-4class-FT-v3/weights/best.pt) · [epoch별 기록](../training_results/yolo26s-4class-FT-v3/results.csv)

### 첫 비교는 학습률 하나로

사용자가 다음 실험을 실행할 때 `finetune_yolo.py` 상단의 `LEARNING_RATE`를 **0.001 → 0.0003**으로 바꾸는 것을 권한다. v2에서 이미 학습한 특징을 얼마나 작게 갱신할지 비교하기 위한 후보값이다. v3과 동일한 v2 `best.pt`, `RESUME_PATH=None`, AdamW, batch 8, `imgsz=640`, warmup 2, 최대 100 epoch, patience 10, 같은 분할과 증강을 사용한다. `RUN_NAME`에는 새 이름을 쓴다. 기본 설정은 실행할 때마다 정수 시드를 새로 뽑는다. 학습률만 비교할 때는 `SEED`에 저장된 v3 설정과 같은 정수 `0`을 명시한다. [팀 학습 코드](../ros2_ws/src/team_07/tools/finetune_yolo.py) · [Ultralytics 파인튜닝 가이드](https://docs.ultralytics.com/guides/finetuning-guide/#optimizer-and-learning-rate-selection)

같은 validation에서 mAP 기준 `best.pt`의 F1과 실행 중 최고 F1을 둘 다 비교한다. F1 최고 가중치도 쓸 계획이라면 다음 실행부터 최고 F1을 갱신한 epoch에만 별도 `best_f1.pt` 하나를 갱신하는 방법이 있다. v3 기록상 선택 기준을 바꿔 얻을 수 있는 최고값은 0.816307이다. 네 클래스별 precision·recall·F1도 기존 validation이 이미 계산하는 `validator.metrics.box.p`, `.r`, `.f1`에서 `ap_class_index` 순서로 읽을 수 있다. 현재 저장된 집계만으로는 어느 클래스의 누락이 가장 많은지 특정할 수 없다.

| 다음 변경을 고려할 조건 | 한 번에 비교할 값 | 판단 근거 |
|---|---|---|
| main의 작은 신호등 recall이 낮을 때 | `mosaic=0.3 → 0.1` | 640 입력의 val 신호등 상자 891개 중 808개(90.7%)의 짧은 변이 16픽셀 미만이다. `imgsz=640`을 유지하고 합성 장면의 비율을 줄여 작은 신호의 recall과 오검출을 함께 비교한다. v3의 `close_mosaic=5`는 예정된 100 epoch의 마지막 5회에 적용되므로 31 epoch에서 끝난 v3에는 적용되지 않았다. |
| sub에서 콘 recall이 다른 클래스보다 낮고 검수한 라벨에서도 같은 경향일 때 | `cls_pw=0.0 → 0.25` | train 상자는 콘 1,552개, 차량 11,602개다. 설치된 8.4.208은 클래스 빈도의 역수에 이 지수를 적용해 분류 손실 가중치를 조정한다. 콘 recall과 함께 콘 precision 및 사람·신호등 recall도 비교한다. |

위 값들은 첫 학습률 비교 결과와 클래스별 오류에 따라 고르는 후속 후보다. val에 자동 라벨이 있어 실제 물체를 제대로 잡고도 오검출로 집계될 수 있다. 차이가 0.0037처럼 작으면 같은 출처·대상 크기에서 대표 누락과 오검출을 원본과 대조한다. 하이퍼파라미터 선택에는 val을 사용하고 test는 최종 비교용으로 둔다. 보고된 macro F1은 검증기의 공통 신뢰도 지점에서 계산한다. docs 추론의 `conf=0.25`를 바꾸면 실제로 표시되는 상자는 달라지지만 이미 기록한 val F1은 그대로다. [라벨 출처·검증 한계](../datasets/prepared/detection/README.md) · [Ultralytics Mosaic 동작](https://docs.ultralytics.com/guides/yolo-data-augmentation/#mosaic-mosaic)

### Batch 8에서 시간을 줄이는 방법

v3은 총 78분 2초가 걸렸다. CSV의 누적 시간 차이에서 첫 epoch를 제외한 중앙값은 **146.3초/epoch**이며 검증 시간도 포함한다. 이전 batch 16 실행의 같은 통계는 135.5초였다. 다만 초기 가중치와 `plots` 설정 등도 달랐다. PyTorch 최대 예약 메모리는 각각 2.949 GB와 5.316 GB였다. [v3 결과](../training_results/yolo26s-4class-FT-v3/README.md) · [이전 실행 기록](../training_results/yolo26s-4class-FT/results.csv) · [이전 메모리 측정](../training_results/yolo26s-4class-FT/README.md)

| 실제로 시간이 드는 곳 | 첫 후보 | 비교 방법 |
|---|---|---|
| PNG 해독·증강을 기다리느라 GPU가 자주 쉬는 경우 | `model.train()`의 `workers`를 2 → 4 | 현재 `WORKERS`는 CPU 계산 스레드도 함께 정한다. 로더 효과만 보려면 CPU 스레드는 2로 두고 로더만 변경한다. 현재 구현은 val worker를 train의 두 배로 요청한다. 같은 batch·입력·검증셋에서 초기 준비 이후의 epoch 시간, train 처리량과 val 시간을 비교한다. |
| GPU가 계속 연산 중이고 역전파 비용이 큰 경우 | 별도 실험에서 `freeze=0 → 5` | 같은 v2 가중치의 앞 5개 레이어를 고정해 해당 부분의 기울기 계산을 줄인다. 사전학습 모델도 `freeze=0`이면 앞쪽부터 다시 학습한다. 빨라지더라도 작은 신호나 보행자의 recall이 떨어지면 채택하지 않는다. |
| worker 조정 후에도 디코딩이 병목이고 RAM이 충분한 경우 | train만 RAM 이미지 캐시 검토 | 640×640 BGR uint8로 train 픽셀만 약 9.87 GB다. 설치 버전의 RAM 여유 검사는 train 캐시에 약 19.74 GB의 가용 RAM을 요구한다. 현재 `LocalTrainer.build_dataset()`이 `cache=None`으로 고정돼 있어 이 선택은 코드에서 train 로더에 전달해야 한다. 조사 시 프로젝트는 18.80 GB로, 디스크 캐시를 둘 공간은 20 GB 상한 안에 부족하다. |

첫 속도 비교는 GPU의 배치 대기 여부에 따라 한 가지를 고른다. 측정 기준은 같은 검증을 포함한 epoch 시간과, 목표 F1을 달성할 때까지의 총시간이다. BF16은 v3에서 이미 사용 중이다. [PyTorch 데이터 로딩 성능 가이드](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#enable-asynchronous-data-loading-and-augmentation) · [Ultralytics 레이어 동결](https://docs.ultralytics.com/guides/finetuning-guide/#freezing-layers)

## 이어 학습과 이전 결과

중간 중단 후 재개할 수 있다. 적어도 한 epoch가 끝나 `weights/last.pt`가 저장된 뒤 학습 터미널에서 `Ctrl+C`로 중단한다. 재개할 때는 실행 중인 이전 프로세스가 종료된 상태에서, 같은 실행의 체크포인트를 가리키도록 코드 내부 설정을 바꾼다.

```python
RESUME_PATH: Path | None = OUTPUT_ROOT / "weights/last.pt"
```

균형 실행을 재개할 때는 `yolo26s-FT-v1-bbox-balanced-622` 실행과 `data_bbox_balanced_622.yaml`을 사용한 중단 체크포인트를 고른다. 원본 train 실행을 재개할 때는 코드 상단의 `OUTPUT_ROOT`를 체크포인트에 기록된 실행 이름에 맞추고 `DATA_YAML = ORIGINAL_DATA_YAML`을 설정한 뒤 해당 체크포인트를 `RESUME_PATH`에 지정한다.

스크립트는 이 값이 있으면 해당 가중치를 불러오고 `resume=True`를 전달한다. 저장된 가중치·가중치 갱신 상태·epoch 등의 학습 상태를 복원한다. 예를 들어 12 epoch 저장 후 13번째 epoch 중간에 멈췄다면 13번째 epoch의 처음부터 다시 진행한다. 중단한 배치 위치까지 그대로 복원하는 방식은 아니다. 새 F1 기록도 재개 이후 validation부터 적용되며 이전 epoch는 공란으로 유지된다.

정상 완료나 조기 종료한 실행은 현재 코드의 `final_eval()`에서 optimizer 상태를 제거한다. 이런 완료 가중치로 시작하는 것은 중단 학습의 재개와 다르다. 설치된 라이브러리는 재개용 상태가 없는 가중치에 `resume=True`를 주면 경고 후 새 학습으로 전환하므로, 완료된 `best.pt`·`last.pt`를 중단 체크포인트로 착각하지 않는다. 클래스·클래스 번호를 바꾸는 작업도 새 학습 구성으로 준비한다.

재개 방식은 [Ultralytics의 중단 학습 재개 안내](https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings)와 현재 설치 코드를 기준으로 한다. 학습 중단·재개 실행은 사용자가 담당한다.

초기 4클래스 중단 실행은 `training_results/yolo26s-main-sub-v1/`에 결과를 남겼다. 당시 `weights/best.pt`와 `weights/last.pt`는 완료된 1 epoch 기준이었다. `results.csv`에는 완료한 epoch의 손실과 val 지표가 기록됐다. [당시 학습 로그](../training_results/yolo26s-main-sub-v1.log)

초기 실행은 Python 3.10에서 학습 로더 2개 worker, 검증 로더 4개 worker, CPU 계산 스레드 2개를 사용했다. 2026-11-23 PC 이전 후 프로젝트 총량 상한을 해제했다. 현재 코드도 체크포인트 저장 전 출력 디스크의 실제 여유 공간이 256 MB 이상인지 확인한다.

프로젝트의 제한에 맞춰 준비한 라벨을 직접 읽는 로더를 사용한다. 학습 중 val을 실행하며 마지막 중복 검증과 라이브러리 라벨 캐시는 생략한다. 외부 실험 추적 연동과 자동 설치·다운로드는 끈다. 이전 가상환경에서는 Ultralytics 설정 초기화의 장치 식별자를 고정 로컬 문자열로 바꿨다. 패키지 재설치 시에는 이 로컬 변경을 별도로 적용해야 한다.

과제 예시 9장의 검출에는 `OpenCV 전처리 → 학습된 YOLO → 원본 좌표 복원`을 적용했다. 후속 평가는 저장한 Unity 원본과 연속 관측을 사용한다. 위 학습 기록의 GPU 사용량과 Unity 동시 추론의 메모리 측정값은 각각의 실행 조건에 기록한다.
