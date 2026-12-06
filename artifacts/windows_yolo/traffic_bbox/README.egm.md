# Windows SSD에서 7클래스 YOLO26s 학습하기

`avsim-yolo26s-7class-traffic-light-windows.zip`에 전처리한 이미지와 YOLO 라벨, 4클래스 v2 초기 가중치, Windows 학습 코드가 들어 있습니다. 17,560장을 train 14,048장, val 878장, test 2,634장으로 나눴습니다. 신호등은 색에 관계없이 `traffic_light` 한 클래스로 묶이며 클래스 ID는 3입니다. 주행에서는 YOLO가 위치를 찾고 OpenCV가 상자 안의 신호색을 판독합니다.

## SSD에 압축 풀기

Windows PowerShell에서 실행합니다. ZIP을 다운로드 폴더에 복사했다고 가정합니다. `$workPath`에 SSD의 새 작업 폴더를 지정합니다. ZIP과 압축을 푼 파일에 약 14.1 GB가 필요하며 가상환경과 학습 결과를 저장할 공간도 확보합니다.

```powershell
$archivePath = Join-Path $env:USERPROFILE 'Downloads\avsim-yolo26s-7class-traffic-light-windows.zip'
$workPath = 'C:\AVSim\yolo-traffic-bbox'
New-Item -ItemType Directory -Path $workPath
tar.exe -xf $archivePath -C $workPath
Set-Location $workPath
```

작업 폴더에 `README.egm.md`, `requirements-windows.txt`, `datasets`, `ros2_ws`, `training_results`가 표시됩니다. 기존 9클래스 ZIP을 따로 풀 필요 없이 이 작업 폴더에서 시작합니다.

## Python 환경 선택

기존 Windows YOLO 가상환경을 준비했다면 그대로 사용합니다. 이전 작업 폴더가 `C:\AVSim\yolo`인 경우 아래처럼 Python 경로를 지정합니다.

```powershell
$yoloPython = 'C:\AVSim\yolo\.venv-yolo\Scripts\python.exe'
```

처음 Windows 학습 환경을 준비할 때만 Python 3.10 x64와 NVIDIA Windows 드라이버를 준비하고 아래 명령을 실행합니다. PyTorch 설치 명령에 CUDA 13.0 런타임이 포함됩니다.

```powershell
py -3.10 -m venv .venv-yolo
$yoloPython = (Resolve-Path '.\.venv-yolo\Scripts\python.exe').Path
& $yoloPython -m pip install --upgrade pip
& $yoloPython -m pip install 'torch==2.14.1+cu130' 'torchvision==0.29.1+cu130' --index-url https://download.pytorch.org/whl/cu130
& $yoloPython -m pip install -r .\requirements-windows.txt
```

아래 명령에서 PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130`, Ultralytics `8.4.208`, CUDA `13.0`이 표시되는지 확인합니다. BF16은 이 학습에서 사용하는 16비트 연산 방식입니다. 마지막 줄에 GPU 이름과 `True`가 표시되면 BF16을 사용할 수 있습니다.

```powershell
& $yoloPython -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

## 새 7클래스 학습 시작하기

```powershell
& $yoloPython .\ros2_ws\src\team_07\tools\finetune_yolo.py
```

동봉한 `training_results\yolo26s-4class-FT-v2\weights\best.pt`를 초기값으로 읽어 새 7클래스 학습을 시작합니다. 640×640 처리본을 SSD에서 읽으며 전체 이미지의 RAM 캐시는 사용하지 않습니다. 설정은 GPU 0, BF16, 배치 32, 데이터 로더 워커 8개, 최대 1000 epoch입니다.

로그와 가중치는 `training_results\yolo26s-7class-traffic-light-80-5-15`에 기록됩니다. 완료한 실행의 `best.pt`는 `ros2_ws\src\team_07\models\event_signal_7class.pt`에도 복사됩니다. WSL에서 주행에 적용하려면 그 파일을 WSL 프로젝트의 같은 상대 경로로 옮깁니다.

## 같은 7클래스 학습 재개하기

학습이 중단됐고 같은 작업 폴더의 `training_results\yolo26s-7class-traffic-light-80-5-15\weights\last.pt`가 있을 때 실행합니다. PowerShell을 새로 열었다면 작업 폴더로 이동하고 `$yoloPython`을 다시 지정합니다.

```powershell
& $yoloPython .\ros2_ws\src\team_07\tools\finetune_yolo.py --resume
```

기존 9클래스 체크포인트는 클래스 구성이 달라 사용할 수 없습니다. 재개에는 현재 7클래스 실행 이름과 데이터 경로, 저장된 epoch와 optimizer 상태가 필요합니다. 새로 시작하려면 ZIP을 별도 폴더에 풉니다.
