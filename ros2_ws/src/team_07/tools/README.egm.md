# 오프라인 데이터·YOLO 도구 — EGM 문서

## Overview

이 폴더의 도구는 시뮬레이터 촬영, 공개 자료의 라벨 준비, OpenCV 전처리, YOLO 학습과 예시 이미지 추론을 담당한다. 기본 `drive.launch.py`에서는 호출하지 않는다. 학습 실행은 사용자가 담당한다.

## Interface

경로의 기준은 프로젝트 루트다. 촬영 도구는 ROS 환경을 불러온 시스템 `/usr/bin/python3`로, 오프라인 YOLO 도구는 `.venv-yolo/bin/python`으로 실행한다.

| 파일·진입점 | 입력 | 출력 |
|---|---|---|
| [collect_target_frames.py](collect_target_frames.py) | v2.1 경로, 이전 판의 공식 결과 파일, 재현 주행의 카메라와 진행 거리 | `datasets/sim_targets` 아래 시드·주행별 촬영 좌표표, 원본 PNG, Unity 결과. `--list`는 좌표만 표시 |
| [prepare_detection_dataset.py](prepare_detection_dataset.py): `main()` | 로컬 COCO128·PennFudan·VOC2007·TraCon·추가 콘·S²TLD 자료, 준비된 YOLO 가중치 | `datasets/prepared/detection`: 이미지 링크·4클래스 상자 라벨·데이터 설정·README |
| [prepare_road_dataset.py](prepare_road_dataset.py): `main()` | CamVid·KITTI 도로 마스크 | `datasets/prepared/road_segmentation`: 이미지 링크·도로 다각형·일부 대조 그림·설정·README |
| [prepare_school_zone_drafts.py](prepare_school_zone_drafts.py): `main()` | `SAMPLES`에 지정한 이미지 3장과 고정 좌표 | `datasets/prepared/school_zone_drafts`: 표지·노면 초안과 대조 그림. 학습 분할 없음 |
| [preprocess_dataset.py](preprocess_dataset.py): `main()` | prepared 검출·도로·보호구역 초안과 docs 미션 이미지 | `datasets/preprocessed`: 640×640 PNG·변환 라벨·설정·집계 README |
| [prepare_event_detection.py](prepare_event_detection.py) | 기존 4클래스 처리본, 이벤트 보강 목록, VOC2007 공식 시험 TAR | `datasets/preprocessed/event_detection_80_5_15`에 640×640 PNG, 라벨, 분할·클래스 통계 |
| [prepare_signal_color_detection.py](prepare_signal_color_detection.py) | 7클래스 이벤트 처리본과 S²TLD·Bosch·BDD100K의 신호 색 주석 | `datasets/preprocessed/event_detection_signal_color_80_5_15`에 9클래스 분할과 색별 통계 |
| [prepare_5class_events.py](prepare_5class_events.py) | 7클래스 분할·640×640 PNG·라벨 | 기존 이미지를 연결하고 횡단보도 제거 및 보호구역 표지 통합 후 새 5클래스 자료 생성 |
| [prepare_collected_yolo_dataset.py](prepare_collected_yolo_dataset.py) | 자동 주행 원본과 Codex가 화면 대조해 보정한 5클래스 CSV, 기존 공개·AVSim 자료 | 새 96장·144상자의 native/640×640 라벨, 전체 train 목록 및 기존 균형 목록 보강 설정. 새 주행은 train에만 배정하며 기존 val/test를 참조하고 기존 출력은 덮어쓰지 않음 |
| [prepare_repeated_yolo_dataset.py](prepare_repeated_yolo_dataset.py) | 자동·수동 수집의 원본·검출 CSV, 기존 보정 라벨, 이전 전체 train | `event_detection_5class_collected_20261202`: 원본 픽셀을 보존한 640×640 이미지·라벨, 전체 train 목록, 검수 대기 목록·출처. 검출 미수신·미검수 음성·저신뢰 프레임은 학습에서 제외하며 기존 val/test를 유지 |
| [prepare_simulation_yolo_dataset.py](prepare_simulation_yolo_dataset.py) | 기존 전처리 자료의 출처·분할·5클래스 라벨과 수집 통합본 | AVSim 이미지로만 train 6,481장·val 175장·test 516장 구성. 이미지 픽셀은 하드링크 또는 복사하고 5클래스 라벨은 별도 복사. 외부 사진과 검수 대기는 제외 |
| [finetune_yolo.py](finetune_yolo.py) | 12월 3일 확인한 최신 `yolo26s-FT-v1-collected-20261202/weights/best.pt`, AVSim 전용 `data.yaml` | SSD의 `yolo26s-FT-v1-simulation-only-20261203`에 저장. 기존 결과가 있으면 날짜·고유값을 붙인 새 폴더에 저장. 완료한 학습의 `best.pt`를 SSD `models/event_signal_5class.pt`에 복사 |
| [detect_event_examples.py](detect_event_examples.py): `main()` | `training_results/yolo26s-4class-FT/weights/best.pt`, docs 이미지 9장 | 패키지의 `detection_results/yolo26s-4class-FT-events`: 개별 그림·전체 그림·README |
| [pose_event_examples.py](pose_event_examples.py): `runner.main()` | `ros2_ws/src/team_07/models/yolo26s-pose.pt`, 같은 docs 이미지 | 패키지의 `detection_results/yolo26s-pose-events` |

검출 도구가 선택한 기존 학습 결과와 현재 학습 스크립트의 새 출력 경로는 서로 다르다. 새 학습이 끝나도 검출 도구가 자동으로 새 가중치를 선택하지 않는다.

주요 내부 호출은 다음과 같다. 다른 패키지에 배포하는 API로 정의된 것은 아니다.

- `predict_frame(model, frame, source)`는 [공통 전처리](../team_07/image_preprocessing.py)의 `letterbox_bgr()`로 준비한 BGR 영상을 모델에 넣고 상자·자세 좌표를 원본 크기로 복원한 `Results`를 반환한다. `pose_event_examples.py`는 runner의 `MODEL`·`OUTPUT`·`TASK`를 바꿔 이 경로를 재사용한다.
- 검출 자료 준비는 `Box.line()`, `ImageRecord`, `normalized_box()`, `pascal_box()`, `image_map()`, `xml_size()`, `xml_box()`, `parse_yolo_box()`로 형식을 맞춘다. `read_coco128()`·`read_penn_fudan()`·`read_voc2007()`·`read_tracon()`·`read_extra_cones()`·`read_s2tld()`를 `collect_records()`에서 묶고, `allowed_pseudo_classes()`·`intersection_over_smaller()`를 사용하는 `run_pseudolabeling()` 뒤 `write_dataset()`·`build_readme()`로 저장한다.
- 도로 자료 준비는 `camvid_road_bgr()`·`camvid_sequence_and_frame()`·`source_rows()`·`split_for()`로 원본과 분할을 정한다. `road_contours()`·`label_text()`로 다각형을 만들고 `ensure_image_link()`·`write_overlay()`·`write_dataset_files()`로 출력한다.
- 전처리는 `Item`·`Stats`, `images()`·`make_items()`로 입력을 모으고 `process()`에서 영상과 라벨을 함께 바꾼다. `check_classes()`는 클래스 범위를 확인하며, `disk_bytes()`·`save()`는 저장 용량을 확인한다. `yaml_with_output_path()`·`report()`는 설정과 집계를 작성한다.
- 학습은 `read_data()`·`check_storage()`와 `run_training()` 내부의 `LocalYOLODataset.get_labels()`를 사용한다. `LocalTrainer`의 `get_dataset()`·`build_dataset()`·`get_model()`은 입력과 초기 모델을 구성하고, `validate()`·`save_metrics()`는 F1을 기록하며 `save_model()`·`final_eval()`은 저장을 담당한다.

## Invariants

- `finetune_yolo.read_data()`는 사람·승용차·콘·신호등 몸체·보호구역 표지의 5개 클래스 순서와 세 분할 경로를 확인한다. [AVSim 전용인 현재 입력](../../../../datasets/preprocessed/event_detection_5class_simulation_only_20261203/README.egm.md)
- 새 수집의 자동 라벨은 사람이 전수 검수한 정답이 아니다. 저장한 모든 상자가 confidence 0.50 이상이고 가시 크기 기준을 만족하는 양성 프레임만 train에 추가한다. 저신뢰 상자만 지워 다른 물체를 배경으로 만들지 않고 이미지 전체를 검수 대기로 둔다. 자동 검출 0개와 결과 미수신 사진은 빈 라벨로 학습시키지 않는다. 기존 Codex 보정 라벨을 우선 적용한다.
- 현재 기본 train은 AVSim 기존 주석 2,777장과 수집 자동 라벨 3,704장인 6,481장이다. val/test도 AVSim만 포함한다. 출처 이름과 원본 경로를 함께 확인하며 `origin`에 avsim이 들어 있다는 이유로 외부 표지판 사진을 포함하지 않는다.
- 초기 가중치는 최신 수집 통합 학습의 `best.pt`다. `RESUME_PATH=None`으로 optimizer·epoch를 이어받지 않는 새 학습을 준비한다. `CACHE=False` 등 기존 하이퍼파라미터는 유지했다. 이전 m001·혼합 train 20,600장 구성은 과거 실험으로 보관한다.
- 검출 준비는 VOC·TraCon의 기존 분할을 사용하며 S²TLD 720 자료는 train, 1080 자료는 날짜별 val/test로 나눈다. COCO128·PennFudan·추가 콘 자료는 train이다. 자동 라벨도 포함하므로 독립적으로 검수한 정답 성능과 구분한다.
- 도로 준비의 `split_for()`는 CamVid `0006R0`와 KITTI `umm`을 val로 두고 나머지를 train으로 둔다. 일반 도로 영역을 준비하며 자차로·정지선 라벨로 바꾸지 않는다.
- `preprocess_dataset.make_items()`는 검출 train/val/test와 도로 train/val을 유지한다. 보호구역 초안과 docs 이미지는 별도 그룹이다. 출력이 남아 있으면 대응 파일을 다시 쓰며, 이번 입력에 없는 과거 출력까지 정리하지 않는다.
- PC로 옮기면서 프로젝트 총량 상한을 해제했다. `preprocess_dataset.save()`는 출력 디스크에 파일 크기와 8 MiB의 여유가 있는지 확인한다. `finetune_yolo.check_storage()`는 체크포인트를 쓸 디스크에 256 MB의 여유가 있는지 확인한다.
- WSL의 새 학습은 `finetune_yolo.py` 상단의 `TRAIN_HYPERPARAMETERS`를 사용한다. `BATCH_SIZE`, `GPU_DEVICE`, `WORKERS`, `CACHE`, `EARLY_STOPPING_PATIENCE`는 새 학습과 이어 학습에 전달한다. `prepare_output()`은 기존 결과를 옮기지 않고 필요할 때 날짜·고유값을 붙인 새 폴더를 반환하며, `run_training()`이 이 경로를 학습기에 전달한다. 이어 학습은 해당 체크포인트의 결과 폴더를 유지한다. `validate()`는 클래스별 F1의 평균을 기록한다. [WSL 실행 방법](../../../../docs/windows-ssd-next-steps.md)
- 예시 추론은 단일 이미지·입력 640·FP16·confidence 0.25다. 영상의 BGR·uint8 형식을 공통 전처리에 맡기며 RGB·텐서·정규화는 라이브러리 경로를 따른다.

## Side Effects

- 검출 자료 준비의 `main()`은 출력 폴더가 비어 있지 않으면 중단한다. 실행하면 GPU로 자동 라벨을 보완하고 이미지 링크·라벨·문서를 쓴다. 중간 실패 시 부분 출력이 남을 수 있다.
- 도로 준비의 `ensure_image_link()`는 하드링크를 우선하며 지원되지 않는 파일시스템 조건에서는 상대 심볼릭 링크를 사용한다. 기존 이미지가 다른 원본이면 거부하지만 라벨·그림·문서는 덮어쓸 수 있다.
- 보호구역 준비는 지정된 세 이미지의 표지·노면 초안을 쓴다. 현재 샘플에 노면 다각형이 없다고 과거 노면 라벨까지 삭제하지는 않는다.
- 전처리는 PNG·변환 라벨·설정·집계 파일을 저장한다. 원본 분할별 이미지와 라벨을 입력으로 읽으며 원본을 전처리 출력으로 덮어쓰지 않는다.
- 학습은 CUDA 메모리와 CPU worker를 사용하고 가중치·지표·그림·README를 기록한다. `final_eval()`은 완료 가중치에서 optimizer 상태를 제거하므로 완료 가중치와 중단 재개용 체크포인트를 구분한다.
- 예시 검출은 이미지 9장·전체 그림·README를 쓰고 별도 스레드에서 GPU 메모리를 관측한다. 모듈 로드 시 경로와 환경 변수 설정도 발생한다. 이 결과를 차량 명령으로 발행하지 않는다.

## Verification

문서화에서는 7개 소스의 정의와 실행 경로를 읽었다. 데이터 재생성·학습·추론은 실행하지 않았다. 공통 좌표 변환에는 [기존 전처리 테스트](../test/test_image_preprocessing.py)가 있으며, 데이터 전체 라벨 품질이나 실제 주행 성능은 이 계약 문서의 확인 범위가 아니다.
