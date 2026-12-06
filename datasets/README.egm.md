# 공개 원본과 이벤트 신호색 학습 자료

## 2026-12-03 현재 기본 학습은 AVSim 전용

사용자 요청에 따라 현재 `finetune_yolo.py`의 기본 입력을 [시뮬레이션 전용 자료](preprocessed/event_detection_5class_simulation_only_20261203/README.egm.md)로 변경했다. **train 6,481장·val 175장·test 516장** 모두 AVSim 수집 카메라·기존 영상 변형·과제의 AVSim 예시 이미지다. 외부 도로·표지판 사진은 제외하며 기존 주행 단위 분할을 유지한다. 기존 자료와 자동 수집의 보정 중복 96장은 한 번만 포함하고 검수 대기는 추가하지 않는다.

시작 가중치는 12월 3일 확인한 최신 `training_results/yolo26s-FT-v1-collected-20261202/weights/best.pt`다. 새 결과는 SSD의 `training_results/yolo26s-FT-v1-simulation-only-20261203`에 구분해 저장하도록 연결했다. 이전 m001·혼합 데이터 구성은 과거 실험으로 보존한다. 학습 실행은 사용자가 담당한다.

새 구성의 수집 자동 라벨 3,704장은 전수 검수 정답과 구분한다. val에는 콘 정답이 없고 test에는 차량·콘 정답이 없다. 클래스별 정답 수와 출처는 전용 자료의 `class_stats.csv`, `source_stats.csv`에서 확인한다. [준비 코드](../ros2_ws/src/team_07/tools/prepare_simulation_yolo_dataset.py) · [학습 코드](../ros2_ws/src/team_07/tools/finetune_yolo.py)

## 2026-12-02 수집 자료 전처리와 학습 연결

자동 수집과 수동 수집의 카메라 원본 14,291장·16개 주행 묶음을 [수집 통합본](preprocessed/event_detection_5class_collected_20261202/README.egm.md)으로 준비했다. 기존 Codex 보정 라벨을 우선하고, 저장된 모든 객체 상자의 신뢰도가 0.50 이상이며 가시 크기를 만족하는 양성 프레임만 새 train에 편입했다. 신규 자동 라벨은 **3,704장·7,000상자**이며 전수 검수 정답과 구분한다. 검수 대기 10,403장과 중복 88장은 새 학습에 편입하지 않았고, 기존 보정 96장은 이전 처리본을 재사용했다. 미수신·검출 0개·저신뢰 사진을 빈 정답으로 학습시키지 않는다.

기존 전체 train 16,896장에 신규 3,704장을 추가해 기본 **train 20,600장**을 구성했고 val 1,050장·test 3,150장은 유지했다. 이전 균형 선별 1,255장과 구분한다. 같은 픽셀의 수집 이미지는 추가로 중복 편입하지 않고, 코스 좌표나 미션 배치는 학습 입력으로 쓰지 않는다. 실제 Ultralytics 학습 목록 해석, 모든 이미지·라벨의 존재, m001 가중치의 CPU 로드와 5클래스 일치를 확인했다. [준비 코드](../ros2_ws/src/team_07/tools/prepare_repeated_yolo_dataset.py) · [학습 코드](../ros2_ws/src/team_07/tools/finetune_yolo.py) · [확인 결과](../artifacts/collected_train_preparation_20261202/validation.txt)

12월 2일 당시 초기 모델은 이전 시험 최고 m001, 결과는 SSD의 `training_results/yolo26s-FT-v1-collected-20261202`였으며 RAM 영상 캐시는 껐다. 현재 기본값은 위의 12월 3일 AVSim 전용 구성이다.

## 2026-12-02 무작위 이벤트 판 반복 수집

프로젝트 루트에서 ROS와 워크스페이스를 순서대로 source한 뒤 `ros2 launch datasets/sim_targets/repeat_collect.launch.py`로 실행한다. 새 이벤트 판·수집 주행을 반복하며 1초 간격 원본과 검출 표시 이미지를 회차별로 보관한다. 360초 동안 odom 위치 변화가 0.5 m에 도달하지 않으면 현재 판을 종료하고 다음 판으로 진행한다. 기본값은 Ctrl+C까지 계속 반복이다.

`autonomous_yolo/batch_<시각_KST>/`의 `rounds.csv`는 촬영 그룹·시드·종료 원인·이미지 수·공식 완료 여부를 기록한다. 회차 폴더에는 원본·예측·주행 CSV와 공식 결과가 남는다. 같은 회차의 인접 영상은 같은 데이터 분할에 두며 학습에는 별도 정답 라벨 검수가 필요하다. [실행과 저장 구조](sim_targets/README.egm.md#여러-판을-자동으로-반복-수집)

## 2026-12-01 자동 주행 이미지 보정

사용자가 실행한 이벤트 포함 자동 주행의 원본 1,033장 중 대표 장면 98장을 원본·확대 영상으로 대조했다. Codex의 시각 보정으로 96장·144상자를 학습용에 추가하고, 형태가 불분명한 2장은 제외했다. 새 주행은 전부 train이며 기존 val/test는 유지한다. 기존 균형 목록 1,159장에 보정 96장을 붙인 구성과 전체 train 16,896장 구성의 YAML을 함께 준비했다. 학습·가중치 변경은 실행하지 않았다. [보정 근거·대조 그림](prepared/avsim_autonomous_review_20261201/README.egm.md) · [학습용 출력과 두 설정](preprocessed/event_detection_5class_autonomous_review_20261201/README.egm.md)

## 기존 공개 자료 확보 기록

이번 보강에서 원본 사진 또는 원본 배포 파일 61,621,960,814바이트(61.622 GB)를 확인했다. 집계한 자료의 이미지 수를 출처별로 더하면 86,236장이다. 기존 수집분, 변환한 PNG·YOLO 라벨, 예측 이미지, 모델 가중치, 전송 중인 파일은 용량에서 제외했다. 원본 압축본이 있는 출처는 그 안에서 꺼낸 표본을 용량에 다시 더하지 않았다. 1 GB는 10억 바이트다. [파일별 집계 기준](public/raw_inventory_20261125.csv)

| 자료 | 원본 이미지 | 집계 용량 | 집계 대상 | 출처 |
|---|---:|---:|---|---|
| [Argoverse-HD](public/argoverse_hd/Argoverse-1.1/tracking) | 54,446 | 25.337 GB | 원본 이미지 바이트 | [배포](https://www.cs.cmu.edu/~mengtial/proj/streaming/) |
| [Bosch Small Traffic Lights](public/bosch_small_traffic_lights) | 13,427 | 18.311 GB | 원본 RGB 배포본 train.tar.gz 및 test.tar.gz를 각 1회 | [배포](https://zenodo.org/records/12706046) |
| [CMU ROADWork](public/roadwork_cmu) | 8,549 | 10.595 GB | 원본 배포 파일 images.zip 1회 | [배포](https://doi.org/10.1184/R1/26093197) |
| [Audi A2D2](public/a2d2) | 1,384 | 5.172 GB | 대응 마스크를 갖춘 원본 카메라 PNG 바이트 | [배포](https://a2d2-dataset.github.io/) |
| [CeyMo](public/road_markings/ceymo) | 2,887 | 1.711 GB | 원본 이미지 바이트 | [배포](https://github.com/oshadajay/CeyMo) |
| [PASCAL VOC 2007 official test](public/people_vehicles/voc2007_official_test) | 4,952 | 0.451 GB | 공식 시험 배포본 1회 | [배포](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/) |
| [BDD100K 색 표본](public/bdd100k/val_color_subset/images) | 510 | 0.030 GB | 원본 이미지 바이트 | [배포](https://github.com/ucbdrive/bdd100k) |
| [COCO 가로형 신호등](public/traffic_lights/coco_horizontal/images) | 63 | 0.010 GB | 원본 이미지 바이트 | [배포](https://cocodataset.org/#download) |
| [Open Images 차량 신호등](public/traffic_lights/open_images_vehicle_lights/images) | 18 | 0.004 GB | 원본 이미지 바이트 | [배포](https://storage.googleapis.com/openimages/web/download_v7.html) |

Argoverse-HD는 89개 주행의 앞 카메라 프레임이며 공개 2D 주석이 있는 원래 train·val을 받았다. 팀 학습용 표본은 전체 주행 식별자를 유지하고 인접 프레임의 간격을 벌렸다. Bosch는 작은 신호등의 상태별 원본 주석을, ROADWork는 공사 콘과 작업자 주석을 제공한다. ROADWork에서 BDD100K 등 타 자료를 재배포한 발견용 묶음은 집계 대상에서 제외했다. Audi는 내려받은 원본 카메라와 의미 분할 마스크가 실제로 짝을 이룬 경우만 사진 바이트를 셌다. CeyMo는 횡단보도 원본 상자와 마스크가 있는 공식 분할이다. [Argoverse-HD](public/argoverse_hd/README.egm.md) · [Bosch](public/bosch_small_traffic_lights/README.egm.md) · [ROADWork](public/roadwork_cmu/README.egm.md) · [Audi](public/a2d2/README.egm.md) · [CeyMo](public/road_markings/ceymo/README.egm.md)

국내 주행 자료 중 VPGNet은 제작자 설문, SeRM은 제작자에게 소속과 목적을 보내는 신청 절차가 있다. 두 자료는 이번 확보량에서 제외했다. 국내 보호구역 시작·해제 표지와 과제의 소수 예시는 실제 장면에서 판독 가능한 대상을 별도로 주석했다. [VPGNet 배포 안내](https://github.com/SeokjuLee/VPGNet) · [SeRM 배포 안내](https://github.com/SeRM-dataset/dataset) · [국내 자료와 과제 예시 목록](public/mission_signs_supplement/manifest.tsv)

## YOLO 학습에 지정한 분할

공개 원본 9개 출처 86,236장의 전수 배정표에서 각 이미지는 `split=train`이고 원래 출처의 분할도 별도 열에 남겼다. 원본 주석에서 군집 등을 제외한 차량 신호등 위치가 확인되는 사진은 32,760장, 상자는 159,760개다. 전수 배정표에는 마스크만 있는 장면과 공식 주석이 연결되지 않은 장면도 표시한다. 아래 YOLO 데이터는 실제 7클래스 학습 형식으로 준비된 부분이다. [원본별 train 배정표](prepared/all_public_train/manifest.csv) · [출처별 주석 범위](prepared/all_public_train/README.egm.md)

현재 기본 학습 입력은 차량 신호등을 하나의 클래스로 표시한 7클래스 자료다. 준비된 17,560장 중 train은 14,048장, val은 878장, test는 2,634장이다. 신호등 상자 23,511개에는 색이 없어도 위치가 확인된 상자가 포함된다. [현재 학습 데이터와 출처별 구성](preprocessed/event_detection_7class_traffic_light_80_5_15/README.egm.md)

## 이전 색별 검출 자료

2026-11-26에 원본 사진을 직접 판독해 20장·101상자를 추가한 9클래스 확장판을 따로 준비했다. train/val/test는 8,912/557/1,671장이고, 훈련용 세 신호색은 각 859상자다. 색별 원본 주석은 OpenCV 판독 검증에 재사용할 수 있다. [직접 판독 확장판과 원본 상자](preprocessed/event_detection_signal_color_visual_01/README.egm.md)

이전 학습 입력은 9클래스 11,120장이다. train 8,896장, val 556장, test 1,668장으로 80/5/15를 맞췄다. 빨강·황색·초록의 학습 상자는 각각 856개다. 색을 알 수 없는 일반 신호등 상자를 임의의 색으로 지정하지 않았다. 원본 자료에는 프레임별 상자, 픽셀 마스크, 색 주석이 서로 다른 범위로 제공되므로 전체 원본 용량과 이 검출 모델의 학습 이미지 수는 별도로 집계한다. [학습 데이터 안내](preprocessed/event_detection_signal_color_80_5_15/README.egm.md) · [9클래스별 이미지·상자 비율](preprocessed/event_detection_signal_color_80_5_15/class_stats.csv) · [색 균형 검증·시험 목록](preprocessed/event_detection_signal_color_80_5_15/balanced_color_evaluation.csv)

가로형은 차량 신호기 몸체의 형태다. Argoverse-HD에서 가로로 넓은 후보를 골라 주행별로 추적한 신호의 대표 사진과 원본 상자를 대조했다. 링크의 27개 대표 상자는 직접 확인한 사례다. 전체 분할의 가로형 후보 통계는 상자의 가로세로비로 계산한 값이며 색은 원본 상태 주석 또는 개별 시각 검토에 근거한다. [가로형 원본과 확대 예시](prepared/event_additions/argoverse_horizontal_examples.jpg) · [검토한 추적 대상](prepared/event_additions/horizontal_argo_review.csv)

주행 코드는 YOLO가 찾은 전방 차량 신호등의 원본 박스를 OpenCV로 읽어 점등색을 판단한다. [모델과 ROS 토픽](../ros2_ws/src/team_07/models/README.egm.md)
