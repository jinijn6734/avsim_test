# Windows SSD 전송 후 진행 순서

**기존 WSL Python 환경에서 YOLO를 학습하고 Windows SSD에 결과를 저장합니다.** 현재 학습 입력은 AVSim 이미지로만 구성한 5클래스 데이터셋이며, 초기 가중치는 2026-12-03에 확인한 가장 최근 학습 실행의 `best.pt`입니다. 결과·라이브러리 캐시는 Windows SSD에 있습니다.

## 1. WSL에서 보정 데이터를 반영해 학습하기

기존 SSD 번들 이름에는 `7class`가 남아 있습니다. 현재 모델과 학습 자료의 클래스는 5개입니다. 다음 학습기가 읽는 설정은 프로젝트의 보정 데이터셋입니다.

```bash
cd /home/jelly/workspace/avsim-assignment
ls datasets/preprocessed/event_detection_5class_simulation_only_20261203/data.yaml
```

학습 코드의 `DATA_YAML`은 코드 위치에서 프로젝트 루트를 계산해 위 YAML을 찾습니다. 클래스 순서는 사람, 승용차, 공사 콘, 차량 신호기, 어린이보호구역 표지입니다. 현재 구성은 **train 6,481장·val 175장·test 516장**이며 세 분할 모두 AVSim 수집·시뮬레이터 예시 이미지입니다. 외부 실제 도로·표지판 사진은 제외했습니다. train은 기존 AVSim 주석 2,777장과 수집 자동 라벨 3,704장입니다. 이미지와 5클래스 라벨을 새 전용 images/labels 디렉터리에 배치했습니다. [현재 입력과 출처](../datasets/preprocessed/event_detection_5class_simulation_only_20261203/README.egm.md)

현재 시작 가중치는 `SSD_ROOT/training_results/yolo26s-FT-v1-collected-20261202/weights/best.pt`입니다. 확인 시 best.pt 수정 시각은 2026-12-03 00:34:01 KST이며 가장 최근 학습 실행의 파일입니다. 실행마다 자동으로 다른 파일을 고르는 방식은 아니며 코드 상단에 확인한 경로를 지정했습니다. `RESUME_PATH=None`이므로 모델 가중치로 새 학습을 시작하고 optimizer 상태와 epoch는 이어받지 않습니다. 배치 크기·epoch·학습률·CACHE=False 등 기존 설정은 유지합니다.

수집 자동 라벨은 저장된 YOLO 예측이며 전수 검수 정답과 구분합니다. 이전에 선별한 양성 프레임을 사용하고 검수 대기 이미지는 추가하지 않았습니다. 최신 best로 원본을 다시 라벨링한 작업은 아닙니다. 현재 val에는 콘 정답이 없고 test에는 차량·콘 정답이 없어 해당 클래스의 성능은 별도 정답 자료로 확인해야 합니다.

`/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows`를 `SSD_ROOT`로 사용하며 결과는 그 아래 `training_results/yolo26s-FT-v1-simulation-only-20261203/`에 저장합니다. 이미 결과가 있으면 날짜·고유값을 붙인 새 폴더를 사용합니다. 기존 폴더를 이동하지 않아 이전 `-history` 이동 과정의 `PermissionError`를 피합니다. 실제 저장 위치는 시작 로그의 `학습 결과`에 표시되며, `weights/`와 같은 위치에 클래스 ID 순서의 `classes.txt`를 적습니다. 완료 가중치의 복사본은 `SSD_ROOT/models/event_signal_5class.pt`, 라이브러리 캐시는 `SSD_ROOT/.cache/`에 둡니다. 일반 임시 파일은 `/tmp`를 사용합니다. 실행 명령은 다음과 같습니다.

```bash
.venv-yolo/bin/python ros2_ws/src/team_07/tools/finetune_yolo.py
```

### 기존 7클래스 번들을 5클래스로 변환한 과정

최초 변환에서는 아래 명령으로 기존 train 14,048장·val 878장·test 2,634장을 재사용했습니다. 원본 이미지는 같은 SSD에서 하드링크로 공유하고, 새 폴더에 클래스 번호를 바꾼 라벨을 저장했습니다.

```bash
ssd_data=/mnt/c/Users/polra/Downloads/avsim-yolo26s-7class-traffic-light-windows/datasets/preprocessed
/usr/bin/python3 ros2_ws/src/team_07/tools/prepare_5class_events.py --source "$ssd_data/event_detection_7class_traffic_light_80_5_15" --output "$ssd_data/event_detection_5class_school_zone_sign_80_5_15" --image-mode hardlink
```

제거한 횡단보도 상자를 제외하면 당시 좌표 문자열은 기존 자료와 같았습니다. 횡단보도만 있던 사진은 빈 라벨로 남았습니다. 당시 17,560개의 PNG 헤더와 하드링크, 새 라벨 좌표를 전량 대조했고 보호구역 표지 11장의 원본 재투영 최대 차이는 0픽셀이었습니다. [최초 5클래스 자료](../datasets/preprocessed/event_detection_5class_school_zone_sign_80_5_15/README.egm.md) · [당시 표지별 재투영 기록](../artifacts/yolo_5class_sign_preprocessing.csv)

## 2. main/M3 신호색을 데이터셋 사진으로만 평가하기

이하 PowerShell의 `C:\AVSim\...`은 별도 작업 폴더의 예시입니다. 보정 전후 수치는 WSL의 CPU에서 측정했고 Windows 네이티브 결과는 아래 명령으로 대조할 수 있습니다. 주행 코드와 이 평가 도구는 같은 OpenCV 판독 함수를 호출합니다.

정답으로 표시해 둔 신호등 상자를 OpenCV에 주고, 상자 안에서 빨강·황색·초록·`unknown` 중 무엇이 나오는지 확인합니다. CPU에서 640×640 영상과 색 정답 라벨을 읽습니다. 상자 위치를 이미 알고 있을 때 점등색을 얼마나 잘 읽는지 확인하는 단계입니다. [평가 도구](../ros2_ws/src/team_07/tools/evaluate_signal_color.py)

| SSD에 풀어 둔 자료 | 평가에 사용하는 영상 폴더 |
|---|---|
| `avsim-yolo26s-7class-traffic-light-windows.zip` | `datasets\preprocessed\event_detection_7class_traffic_light_80_5_15` |
| `avsim-yolo26s-ver1-windows.zip` | `datasets\preprocessed\event_detection_signal_color_80_5_15` |

7클래스 ZIP의 `traffic_light` 라벨은 신호등 위치를 표시합니다. 색 평가에는 9클래스의 빨강·황색·초록 정답을 사용합니다. 두 학습 ZIP에서 색 정답에 대응하는 영상 2,321장은 분할·파일명·PNG 내용이 같았습니다. 새 CV 평가 ZIP에는 색 라벨, 분할 목록, 평가 코드와 영상 처리 모듈을 담았습니다. 기존 7클래스 또는 9클래스 영상이 SSD에 있으면 작은 CV 평가 ZIP만 추가로 옮깁니다. [CV 평가 ZIP](../artifacts/windows_yolo/cv_only/avsim-signal-color-cv-windows.zip)

아직 SSD에 전처리 영상이 없다면 기존 학습 ZIP을 풉니다. WSL의 전처리 폴더에는 다른 원본 파일을 가리키는 링크가 있고, 두 학습 ZIP에는 해당 영상의 실제 파일이 들어 있습니다. [7클래스 ZIP 안내](../artifacts/windows_yolo/traffic_bbox/README.egm.md) · [9클래스 ZIP 안내](../artifacts/windows_yolo/README.egm.md)

CV 평가 ZIP을 다운로드 폴더에서 SSD의 별도 작업 폴더로 풉니다. `$imagePath`는 이미 풀어 둔 데이터셋에서 `images`가 바로 아래에 있는 폴더를 가리킵니다. 9클래스를 옮겼다면 표의 9클래스 경로를 지정합니다.

```powershell
$cvPath = 'C:\AVSim\cv-check'
$cvArchive = Join-Path $env:USERPROFILE 'Downloads\avsim-signal-color-cv-windows.zip'
$imagePath = Join-Path $env:USERPROFILE 'Downloads\avsim-yolo26s-7class-traffic-light-windows\datasets\preprocessed\event_detection_7class_traffic_light_80_5_15'
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Path $cvPath
tar.exe -xf $cvArchive -C $cvPath
if ($LASTEXITCODE -ne 0) { throw 'CV ZIP 압축 해제 실패' }
Set-Location -LiteralPath $cvPath
Get-Item (Join-Path $imagePath 'images\val')
```

기존 Windows Python 가상환경에 OpenCV·NumPy·PyYAML이 설치돼 있으면 그 환경을 사용합니다. `$cvPython`을 실제 `python.exe` 위치로 바꿉니다.

```powershell
$cvPython = 'C:\AVSim\yolo-traffic-bbox\.venv-yolo\Scripts\python.exe'
& $cvPython -c 'import cv2, numpy, yaml; print(cv2.__version__)'
```

사용할 환경이 없다면 CV 작업 폴더에서 Python 3.10으로 만듭니다.

```powershell
py -3.10 -m venv .venv-cv
$cvPython = (Resolve-Path '.\.venv-cv\Scripts\python.exe').Path
& $cvPython -m pip install -r .\requirements-windows.txt
```

검증 분할부터 실행합니다. 평가 도구는 CV ZIP에 있는 `manifest.csv`와 색 라벨을 기준으로 SSD에서 영상을 읽습니다. 실행할 때마다 `--csv`에 새 파일명을 지정합니다.

```powershell
$cvTool = '.\ros2_ws\src\team_07\tools\evaluate_signal_color.py'
& $cvPython $cvTool --image-root $imagePath --split val --csv .\signal-color-val.csv
```

콘솔에서 전체 상자와 가로형 상자의 표를 각각 확인합니다. 행은 정답 색이고 열은 판독 결과입니다. 특히 정답이 빨강·황색인데 초록을 출력한 건수와, 초록을 `unknown`으로 보류한 건수를 확인합니다. 각 색의 정답 상자 수가 같은 진단 목록은 `--balanced` 옵션으로 확인할 수 있습니다.

판독 기준을 확정하면 같은 SSD 폴더에서 시험 분할을 실행합니다. Windows에서의 재현은 콘솔 표와 CSV의 정답·판독 건수를 대조해 확인합니다.

```powershell
& $cvPython $cvTool --image-root $imagePath --split test --csv .\signal-color-test.csv
```

### 결과 대조와 다음 점검

기본 평가 대상은 `signal_color_candidate.py`입니다. 보정본은 점등부의 중심과 테두리 색을 비교합니다. 어두운 상자에서는 두 밝기 보정에서 같은 색이 나오고 원본 픽셀에도 색 차이가 남아야 합니다. 노란빛이 신호기 가장자리에만 있거나 약한 황록색 반사로 보이면 색을 보류합니다. 가로 신호기의 서로 다른 렌즈에서 빨강과 초록이 함께 켜진 경우에도 단일 색을 보류합니다. 초록 후보와 밝은 정지색 램프의 판정이 충돌하면 `unknown`을 출력합니다. 길쭉한 신호기는 세 위치의 색과 밝기 차이로 빨강·황색을 다시 확인합니다. 작은 상자 가장자리의 청록과 안쪽의 빨강이 서로 다른 지점에 있으면 초록을 보류합니다. 포화된 중심 둘레의 빨간빛과 어두운 초록 주변의 실제 밝기도 확인합니다. 미확정 신호는 램프와 바로 둘레의 채널 차이로 한 번 더 판독합니다. 같은 이미지로 이전 주행 판독기를 비교할 수 있습니다.

```powershell
$base = '.\ros2_ws\src\team_07\team_07\signal_color.py'
& $cvPython $cvTool --image-root $imagePath --split test --classifier $base --csv .\signal-color-test-baseline.csv
Import-Csv .\signal-color-test.csv | Where-Object { $_.actual -in 'red','yellow' -and $_.predicted -eq 'green' } | Select-Object image,label_line,actual,predicted,x1,y1,x2,y2
```

| WSL CPU에서 사용한 정답 상자 | 기존 → 보정 정답 | 기존 → 보정 미확정 | 기존 → 보정 빨강·황색을 초록으로 오판 |
|---|---:|---:|---:|
| 640×640 검증 전체 931개 | 763 → 896 | 133 → 20 | 0 → 0 |
| 640×640 시험 전체 1,600개 | 1,156 → 1,361 | 323 → 175 | 5 → 2 |
| 같은 시험 중 가로형 949개 | 782 → 887 | 120 → 37 | 4 → 2 |
| 같은 가로형 949개를 촬영 원래 해상도에서 판독 | 777 → 906 | 136 → 23 | 2 → 2 |

미확정도 정답률 분모에 포함했습니다. 640×640으로 줄이면 작은 점등부의 픽셀이 달라지므로 Windows 명령의 비교 기준은 표의 앞 세 행입니다. 마지막 행은 원본 파일을 확보하고 상자 좌표까지 대조한 별도 측정입니다. 원본 가로형 시험의 949개 중 929개가 S²TLD에 속합니다. 무미션 AVSim의 정문·다음 교차로 촬영분에서는 두 판독기 모두 60/60이었습니다. [분할별 혼동행렬](../artifacts/main_m3/cv_refinement/current_summary.csv) · [기초 판독 결과](../artifacts/main_m3/cv_refinement/cast_boxes.csv) · [최종 변경 상자](../artifacts/main_m3/cv_refinement/current_changes.csv) · [AVSim 육안 판독 범위](../artifacts/main_m3/avsim_horizontal/README.egm.md)

Windows에서는 먼저 검증 분할의 931개 상자와 혼동행렬을 대조하고, 위 명령이 출력한 시험 이미지의 해당 좌표를 직접 확인합니다. 색이 남아 있는 픽셀이 얼마나 되는지, 배경과 점등부가 섞였는지, 원본 정답에서 차량 신호기를 표시했는지를 봅니다. 다음 보정은 train·val 사례에서 진행하고, 보정 때 사용하지 않은 촬영분에서 빨강·황색을 초록으로 읽은 횟수를 집계합니다. 현재 연결부는 저장 영상으로 확인했습니다. [전방 상자 선택 결과](../artifacts/main_m3/cv_refinement/forward_frames.csv)

## 3. 완료된 5클래스 위치 검출 가중치 준비하기

1단계의 WSL 학습이 완료되면 SSD의 `SSD_ROOT/models/event_signal_5class.pt`에 완료 가중치를 보관합니다. 팀 주행에 적용할 때 사용할 가중치를 확인한 뒤 팀 패키지의 `ros2_ws/src/team_07/models/event_signal_5class.pt`로 별도로 옮깁니다. 새 결과에는 라벨 ID 순서의 `classes.txt`가 포함됩니다. 기존 Windows 7클래스 ZIP에 동봉된 스크립트는 당시의 7클래스 구성을 재현합니다.

## 4. 저장 영상에서 신호등·보호구역·횡단보도 확인하기

완료된 5클래스 모델에서 `traffic_light`와 `school_zone_sign`을 한 번에 조회합니다. 신호기 안에서는 점등색을 읽습니다. 보호구역 표지는 진입 후보를 만들고, 차선 ROI의 붉은 노면과 일반 노면을 OpenCV로 관찰해 속도 제한을 적용하고 해제합니다. 횡단보도는 같은 차로에 있는 반복 흰 도색으로 찾습니다. [노면 검출](../ros2_ws/src/team_07/team_07/road_vision.py) · [검출과 주행 연결](../ros2_ws/src/team_07/team_07/driver.py)

## 5. WSL 무미션 판에서 main/M2·M3 확인하기

프로젝트 루트의 새 터미널 두 개에서 각각 아래 두 줄을 실행합니다.

```bash
source /opt/ros/humble/setup.bash
source ros2_ws/install/setup.bash
```

- 터미널 1에서 `./scripts/run-sim.sh --no-scenario`를 실행합니다. 고정 신호등과 정지선이 있는 판입니다.
- 터미널 2에서 `ros2 launch team_07 drive.launch.py`를 실행합니다. 오른쪽 차로의 직선·곡선 추종, 신호·정지선 검출, 빨강·황색 제동 위치와 초록 재출발을 확인합니다. 이후 M4에서 완주와 도착 정지를 확인합니다. [무미션 주행 절차](../ros2_ws/src/team_07/README.egm.md#현재-mainm2-차선-검출-실행)

수동 시연과 Stage B의 시간 정렬은 모델 학습과 독립적으로 진행할 수 있습니다. 별도의 무미션 판을 열고 `record_demo`와 `teleop_keys`로 시연 한 판의 센서와 실제 명령을 기록합니다. Stage B에서는 결정 시점마다 과거 센서와 명령을 10 Hz의 20시점으로 맞추고 시간 순서·결측·리셋 경계를 확인합니다. [수동 시연 세 터미널](../ros2_ws/src/team_07/README.egm.md#수동-시연을-학습용으로-기록하기) · [Stage B 시간 정렬](../AVSim_Codex_Research_Implementation.md#b1-시간-정렬-규칙)

## 6. 무작위 미션을 같은 주행에 연결하기

무미션 판에서 기본 기능을 확인한 뒤 `./scripts/run-sim.sh`로 새 무작위 판을 엽니다. 두 터미널의 환경 준비와 팀 launch는 5단계와 같습니다. 보행자·차량·콘·보호구역 판단을 같은 제어 흐름에 연결하고, 신호·양보·속도 위반 여부를 공식 결과에서 확인합니다. [미션](assignment/student-guide.md#5-미션) · [평가 기준](assignment/student-guide.md#6-스스로-점검하기)

Stage E를 재개할 때는 완료된 YOLO의 영상 특징과 Stage B 센서 이력을 결합해 새 목표 속도와 조향각을 예측합니다. [Stage E](../AVSim_Codex_Research_Implementation.md#8-stage-e-base-architecture--imitation-learning)
