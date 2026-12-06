# 차량 신호등과 이벤트 검출용 7클래스 데이터

main/M3에서는 YOLO가 차량 신호등 몸체를 `traffic_light` 상자로 찾고, OpenCV가 상자 안에서 점등 색을 읽는다. 같은 YOLO는 사람·승용차·공사 콘·횡단보도·어린이보호구역 시작 및 해제 표지의 위치도 찾는다. YOLO용 신호등 상자는 점등 색과 관계없이 모두 클래스 3이다. Bosch에서 꺼짐·화살표 상태로 기록한 상자와 BDD100K에서 색 정보 없이 기록한 위치 상자도 포함한다.

| 분할 | 이미지 | 비율 | 라벨 상자 | 차량 신호등 상자 |
|---|---:|---:|---:|---:|
| train | 14,048 | 80% | 70,851 | 19,062 |
| val | 878 | 5% | 6,071 | 1,481 |
| test | 2,634 | 15% | 12,679 | 2,968 |
| 전체 | 17,560 | 100% | 89,601 | 23,511 |

| ID | 클래스 | train 이미지 | train 상자 | val 상자 | test 상자 |
|---:|---|---:|---:|---:|---:|
| 0 | `person` | 5,212 | 13,492 | 1,366 | 2,367 |
| 1 | `car` | 6,430 | 33,554 | 2,967 | 6,424 |
| 2 | `traffic_cone` | 1,034 | 4,112 | 250 | 689 |
| 3 | `traffic_light` | 6,092 | 19,062 | 1,481 | 2,968 |
| 4 | `crosswalk` | 619 | 624 | 5 | 229 |
| 5 | `school_zone_start` | 4 | 4 | 1 | 1 |
| 6 | `school_zone_end` | 3 | 3 | 1 | 1 |

`train 이미지`는 해당 클래스의 상자가 한 개 이상 있는 사진 수다. 한 사진이 여러 클래스에 집계될 수 있다. 차량 신호등 중 상자의 폭이 높이의 1.5배 이상인 장면은 train 654상자, val 106상자, test 1,560상자다. 보호구역 표지와 val 횡단보도는 표본 수가 적다. 원본 출처별 주석 범위가 달라 검출 지표를 읽을 때 해당 출처의 라벨 범위를 함께 확인한다. [클래스별 상자·이미지 비율](class_stats.csv) · [가로세로비 통계](traffic_light_shapes.csv)

## 원본과 분할

기존 7클래스 16,540장의 분할을 유지했다. 보강판에서 767장을 추가하고, BDD100K 228장과 Argoverse-HD 25장의 공식 위치 주석을 더해 80/5/15를 맞췄다. Argoverse-HD 추가 프레임은 기존 촬영 그룹의 분할을 따르고 같은 주행에서 이미 사용한 프레임과 1초 이상 간격을 두었다. [기존 7클래스 자료](../event_detection_80_5_15/README.egm.md) · [직접 판독 확장판](../event_detection_signal_color_visual_01/README.egm.md) · [이미지별 원본과 라벨 범위](manifest.csv)

| 추가 출처 | train | val | test |
|---|---:|---:|---:|
| Bosch Small Traffic Lights | 400 | 0 | 73 |
| BDD100K | 408 | 24 | 78 |
| Argoverse-HD | 1 | 23 | 1 |
| ROADWork 직접 판독 | 7 | 1 | 1 |
| Unity 정문 검증 장면 | 0 | 3 | 0 |

최근 직접 판독한 사진 20장 중 9장은 새 사진으로 추가했다. 기존 분할에 있던 11장의 라벨은 직접 판독한 상자를 합쳐 갱신했다. 같은 물체를 가리키는 상자 37쌍에는 직접 판독한 좌표 한 개씩을 사용했다. 원본에서 확인한 보행자 신호기 3개와 공사 화살표 안내판 1개는 차량 신호등 라벨에서 제외했다. [수기 원본 좌표](../event_detection_signal_color_visual_01/manual_boxes.csv) · [출처별 이미지 수](source_stats.csv)

640×640 OpenCV 처리본을 사용한다. 신규 원본에는 종횡비를 보존하는 크기 조정과 여백 채우기를 적용하고 위치 상자도 같은 좌표계로 옮겼다. 기존 처리본은 상대 링크로 재사용한다. 링크가 가리키는 이미지 파일의 실제 내용까지 합산한 크기는 train 이미지·라벨 약 5.47 GB, 전체 분할 약 6.92 GB다. [학습 데이터 설정](data.yaml)

## 학습 연결

현재 WSL 학습 진입점은 Windows SSD에 풀어 둔 같은 7클래스 자료와 COCO 사전학습 `models/yolo26s.pt`를 사용한다. 가중치와 클래스 이름은 `training_results/yolo26s-FT-v1/`에 저장한다. 완료된 best 가중치는 `ros2_ws/src/team_07/models/event_signal_7class.pt`에도 복사한다. [WSL 설정과 실행](../../../docs/windows-ssd-next-steps.md) · [학습 코드](../../../ros2_ws/src/team_07/tools/finetune_yolo.py)

```bash
.venv-yolo/bin/python ros2_ws/src/team_07/tools/finetune_yolo.py
```
