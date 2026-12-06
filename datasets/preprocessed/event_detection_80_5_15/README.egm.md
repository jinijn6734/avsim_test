# main/M3·sub 이벤트 검출 학습 데이터

전방 영상에서 신호등과 이벤트 판단에 필요한 물체를 찾기 위한 YOLO 7클래스 데이터다. 16,540장을 train·val·test에 정확히 80%·5%·15%로 배정했다. 과제 예시 9장은 모두 train에 넣었다. 보행자가 실제로 건너는지, 신호가 어떤 색인지, 정지선과 차량의 거리가 얼마인지는 런타임에 추가로 판단한다. [학생 안내서 5절](../../../docs/assignment/student-guide.md#5-미션)

| 분할 | 이미지 | 비율 |
|---|---:|---:|
| train | 13,232 | 80% |
| val | 827 | 5% |
| test | 2,481 | 15% |

train 상자 비율의 분모는 train 전체 상자 62,718개다. `train 이미지`는 해당 클래스가 한 번 이상 표시된 이미지 수다. 한 장에 여러 클래스가 함께 나올 수 있다. 전체 분할의 클래스별 이미지 비율과 상자 비율도 저장했다. [클래스별 통계](class_stats.csv)

| 클래스 | 사용 장면 | train 상자 | train 상자 비율 | train 이미지 | val 상자 | test 상자 |
|---|---|---:|---:|---:|---:|---:|
| `person` | 횡단·대기·가림 뒤에 나타나는 보행자 | 12,661 | 20.187% | 5,033 | 1,063 | 2,182 |
| `car` | 끼어들거나 정차한 승용차 | 29,400 | 46.876% | 6,019 | 2,567 | 5,583 |
| `traffic_cone` | 차로를 막는 공사 콘 | 4,161 | 6.634% | 1,029 | 246 | 695 |
| `traffic_light` | 차량 신호등의 몸체 | 15,868 | 25.301% | 5,284 | 1,232 | 2,508 |
| `crosswalk` | 노면 횡단보도의 보이는 구간 | 621 | 0.990% | 616 | 2 | 229 |
| `school_zone_start` | 어린이보호구역으로 들어갈 때 보는 표지 | 4 | 0.006% | 4 | 1 | 1 |
| `school_zone_end` | 어린이보호구역 해제 표지 | 3 | 0.005% | 3 | 1 | 1 |

폭이 높이의 1.5배 이상인 신호등 상자를 가로형 후보로 집계했다. 각 분할의 신호등 상자 중 train 586개(3.7%), val 93개(7.5%), test 1,549개(61.8%)다. 상자 모양으로 계산한 값이다. 모든 차량 신호등 상자의 클래스는 `traffic_light`다. [분할·출처별 신호등 상자](traffic_light_shapes.csv)

## 원본과 분할

기존 4클래스 전처리 결과에서 11,692장을 가져왔고 공개 보강분과 과제 예시 4,848장을 추가했다. 기존 이미지에 대한 상대 링크와 별도로 복사한 라벨을 이 폴더에 두었다. 새 이미지는 OpenCV에서 비율을 유지하고 640×640 여백을 채웠으며 같은 좌표 변환을 상자에도 적용했다. 대량으로 내려받은 공개 영상 중 실제 선택한 프레임은 목록에서 확인할 수 있다. [이미지별 원본과 분할](manifest.csv) · [출처별 통계](source_stats.csv)

| 보강 출처 | train | val | test |
|---|---:|---:|---:|
| 과제 예시 | 9 | 0 | 0 |
| Wikimedia 국내 도로 | 6 | 1 | 1 |
| 한국도로교통공단 문제은행 | 1 | 2 | 2 |
| COCO 2017 가로형 신호등 | 62 | 1 | 0 |
| Open Images 차량 신호등 | 0 | 8 | 10 |
| CeyMo 횡단보도 | 610 | 0 | 228 |
| Argoverse-HD 전방 영상 | 1,498 | 104 | 419 |
| ROADWork 공사 구간 | 799 | 50 | 150 |
| VOC2007 공식 시험 | 0 | 2 | 885 |

- Argoverse는 한 주행의 프레임을 같은 분할에 넣었다. CeyMo 횡단보도는 제공 기관의 train·test를 따랐다. 같은 전처리 PNG와 같은 COCO 이미지 ID는 분할 전에 중복을 제거했다. [Argoverse-HD 원본 안내](../../public/argoverse_hd/README.egm.md) · [CeyMo 연구자 배포 페이지](https://github.com/oshadajay/CeyMo)
- ROADWork는 GPS 위치와 원본 촬영 영상을 기준으로 분할했다. 원본의 `Cone`을 공사 콘, `Worker`를 사람으로 옮겼다. 해당 출처의 사람 검출 결과는 작업자 상자를 기준으로 읽는다. [ROADWork 배포](https://doi.org/10.1184/R1/26093197)
- 학습 초기값으로 쓰는 v7의 기존 train 장면은 새 train에만 배정했다. 기존 S²TLD는 촬영 날짜·폴더, VOC2007은 촬영자, 국내 표지 사진은 장소 단위로 묶었다. 80/5/15를 맞추기 위해 기존 VOC2007 자료와 촬영자가 겹치지 않는 공식 시험 사진을 골라 val·test에 추가했다. 새 test에는 이전 비교에서 사용한 S²TLD·TraCon 장면과 이번에 처음 쓰는 공개 표본이 함께 있다. [VOC2007 공식 배포](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/index.html)
- Wikimedia와 과제 예시의 상자는 원본 사진을 대조해 팀 주석으로 작성했다. 해제 표지는 옥천 삼양교의 세 사진을 train에, 한국도로교통공단 문제은행의 서로 다른 실제 도로 사진을 val·test에 넣었다. 확인한 구역 표지 장면은 장소 수가 적다. 문제은행에서 추출한 사진의 문항은 이미지 이름과 출처 목록에 적었다. [원본 PDF](../../public/mission_signs_supplement/20260309_1_2_license_question_bank.pdf) · [공공데이터 이용 조건](https://www.data.go.kr/data/15054986/fileData.do) · [국내 표지·과제 예시 출처](../../public/mission_signs_supplement/manifest.tsv)
- Open Images는 원본의 validation·test 분할을 유지했다. 눈으로 차량 신호가 보이는 장면을 골랐으며 공식 상자에서 사람·승용차·신호등 좌표를 옮겼다. COCO 보강 사진은 신호 몸체가 가로인 장면을 확인한 뒤 사용했다. [Open Images 배포](https://storage.googleapis.com/openimages/web/download_v7.html) · [사진별 라이선스](../../public/traffic_lights/open_images_vehicle_lights/image_credits.csv)

`annotation_scope`는 출처에서 상자를 옮긴 범위를 나타낸다. CeyMo는 횡단보도만, Argoverse-HD는 사람·승용차·신호등을 표시한다. 직접 표기한 소수 도로 사진과 기존 4클래스 자료도 일부 대상이 빠져 있다. 지표를 읽을 때에는 클래스별로 원본 라벨이 있는 출처를 확인해야 한다. 이번에 확인한 결과는 이미지·라벨·분할의 구성이다.

## 7클래스 학습 구성

7클래스 데이터 설정은 비교용 입력으로 보관했다. 사용자 학습의 기본 진입점은 빨강·노랑·초록을 직접 검출하는 9클래스 자료를 읽는다. [7클래스 데이터 설정](data.yaml) · [현재 학습 구성](../event_detection_signal_color_80_5_15/README.egm.md)

원본과 증보 목록을 이용해 이 폴더를 새로 만들 때에는 출력 경로가 없는 상태에서 전처리 도구를 실행한다. [분할 생성 코드](../../../ros2_ws/src/team_07/tools/prepare_event_detection.py)

```bash
/usr/bin/python3 ros2_ws/src/team_07/tools/prepare_event_detection.py
```
