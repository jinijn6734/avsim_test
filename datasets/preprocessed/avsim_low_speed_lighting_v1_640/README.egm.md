# AVSim 저속 주행의 640×640 라벨 자료

일곱 번의 저속 주행에서 저장한 카메라 원본 5,007장을 학습용 640×640 PNG로 전처리했다. 각 프레임을 한 번씩 다시 열어 팀의 학습 전처리 함수와 픽셀이 일치하는지 확인했다. [프레임별 이미지·원본·분할·여백](frames.csv) · [640 입력의 신호기와 보호구역 표지 예시](preprocessing_examples.jpg)

| 항목 | 기준 |
|---|---|
| 카메라 영상 | 640×480, 8비트 RGB 카메라 PNG |
| 학습 및 두 인식기의 입력 | 640×640 BGR, 위·아래 회색 80픽셀씩, 여백 값 114 |
| 상자의 기준 | 저장된 640×640 PNG의 좌상단, `class_id xmin ymin xmax ymax`, 오른쪽과 아래쪽 끝점 제외 |
| 유효 영상 범위 | x ∈ [0, 640), y ∈ [80, 560) |
| 클래스 ID | 0 사람, 1 승용차, 2 공사 콘, 3 차량 신호기 몸체, 4 어린이보호구역 표지 판재 |

YOLO는 640×640 영상에서 신호기 몸체와 보호구역 표지를 찾는다. OpenCV는 그 영상의 선택된 신호기 상자 안에서 실제 점등색을 읽는다. 예를 들어 원본의 `(100,40)–(128,51)`은 학습 이미지의 `(100,120)–(128,131)`에 해당한다. 학습 이미지 위에서 확정한 좌표는 너비와 높이 640으로 직접 정규화한다. [공통 이미지 전처리](../../../ros2_ws/src/team_07/team_07/image_preprocessing.py) · [실행 시 신호 선택](../../../ros2_ws/src/team_07/team_07/signal_state.py)

`images/<seed>/`에 주행별 PNG가 있다. `draft_labels/`에는 PNG를 직접 읽고 만든 1차 라벨, `labels/`에는 클래스와 픽셀 경계를 다시 확인한 라벨을 저장한다. 진행 상태표에서 `pending`은 1차 판독 대기, `draft_positive`와 `draft_empty`는 독립 재검토 대기다. `verified_positive`와 `verified_empty`는 재검토를 마친 프레임이다. [현재 프레임별 상태](label_status.csv) · [640 기준 수동 판독표](../../prepared/avsim_low_speed_lighting_v1/reviews_640/)

과거 640×480 좌표는 비교용 초안이다. 라벨링과 재검토에는 이 폴더의 PNG를 사용한다. [전처리 실행 코드](../../../ros2_ws/src/team_07/tools/preprocess_avsim_review_images.py) · [YOLO 라벨 출력 코드](../../../ros2_ws/src/team_07/tools/export_avsim_canvas_labels.py)

일곱 주행의 5,007장을 모두 독립 검토했다. 4,694장에는 한 개 이상의 가시 객체가 있고, 313장에는 확정한 상자가 없다. YOLO 텍스트에서 복원한 클래스 ID와 네 경계를 수동 판독표와 전부 대조했다. 640×640 기준 최대 좌표 복원 오차는 소수점 아래 여덟 자리에서 0픽셀이었다. 표지가 동시에 두 개 보일 때 진입판과 해제판은 각각 ID 4 상자로 기록했다. 한두 픽셀의 조각이 지주·벤치 등과 분리되지 않는 장면은 해당 프레임 메모에 남겼다. [분할별 검수 통계](verified_class_counts.csv) · [독립 검토 기록](../../prepared/avsim_low_speed_lighting_v1/audit_640/)
