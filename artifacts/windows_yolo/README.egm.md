# Windows에서 팀 9클래스 YOLO26s 학습하기

`avsim-yolo26s-ver1-windows.zip`에는 OpenCV 전처리를 마친 이미지·라벨, 학습 코드, 첫 학습에 썼던 4클래스 초기 가중치, 9클래스 학습 기록과 체크포인트가 들어 있습니다. 체크포인트는 완료한 epoch의 가중치와 가중치를 갱신하는 데 쓰는 optimizer 상태를 함께 저장한 파일입니다. `--resume`을 사용하면 저장된 다음 epoch부터 이어집니다.

## 압축 풀기와 Python 준비

로컬 NTFS SSD에 `C:\AVSim\yolo` 같은 작업 폴더를 만들고 ZIP을 풉니다. ZIP과 압축을 푼 파일에 약 9.8 GB가 필요합니다. Python 가상환경과 학습 결과가 들어갈 여유 공간도 확보합니다. 작업 폴더 바로 아래에 `README.egm.md`, `requirements-windows.txt`, `datasets`, `ros2_ws`, `training_results`가 보여야 합니다. 이 안내는 Windows PowerShell에서 직접 실행하는 YOLO 학습 절차입니다.

ZIP을 Windows의 다운로드 폴더에 복사한 경우, 다음 명령으로 새 SSD 작업 폴더에 풀 수 있습니다. 경로는 실제 SSD에 맞게 바꿉니다.

```powershell
$archivePath = Join-Path $env:USERPROFILE 'Downloads\avsim-yolo26s-ver1-windows.zip'
$workPath = 'C:\AVSim\yolo'
New-Item -ItemType Directory -Path $workPath
tar.exe -xf $archivePath -C $workPath
```

- Windows용 CPython 3.10 x64를 설치합니다. 기존 3.10 x64가 있으면 그대로 사용합니다. Python.org 설치 프로그램을 쓰는 경우 `Windows installer (64-bit)`를 선택하고 Python Launcher를 설치합니다. [Python.org Windows 설치 파일](https://www.python.org/downloads/release/python-31011/#files)
- CUDA 13.0을 지원하는 NVIDIA Windows 드라이버가 필요합니다. RTX 3060을 사용한다면 그 모델의 Windows용 드라이버를 선택합니다. 아래 PyTorch 배포 파일에 학습용 CUDA 런타임이 포함되어 있어 별도 CUDA Toolkit 설치는 필요 없습니다. [NVIDIA 드라이버](https://www.nvidia.com/en-us/drivers/) · [CUDA 드라이버 호환성](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

PowerShell에서 아래 명령을 실행합니다. 다른 폴더에 풀었다면 `Set-Location`의 경로를 바꿉니다. 첫 Python 명령에서 `3.10`과 `64`를 확인합니다.

```powershell
Set-Location 'C:\AVSim\yolo'
py -3.10 -c "import struct, sys; print(sys.version); print(struct.calcsize('P') * 8)"
nvidia-smi
py -3.10 -m venv .venv-yolo
$yoloPython = (Resolve-Path '.\.venv-yolo\Scripts\python.exe').Path
& $yoloPython -m pip install --upgrade pip
& $yoloPython -m pip install 'torch==2.14.1+cu130' 'torchvision==0.29.1+cu130' --index-url https://download.pytorch.org/whl/cu130
& $yoloPython -m pip install -r .\requirements-windows.txt
```

원본 학습 환경의 PyTorch는 `2.14.1+cu130`, torchvision은 `0.29.2+cu132`입니다. Windows는 원본과 같은 PyTorch CUDA 13.0에 공식 설치 조합인 `torchvision 0.29.1+cu130`을 사용합니다. 학습 라이브러리는 원본과 같은 `Ultralytics 8.4.208`입니다. [PyTorch 설치 안내](https://pytorch.org/get-started/previous-versions/#v2141) · [CUDA 13.0 PyTorch 배포 목록](https://download.pytorch.org/whl/cu130/torch/) · [CUDA 13.0 torchvision 배포 목록](https://download.pytorch.org/whl/cu130/torchvision/) · [Ultralytics 8.4.208](https://pypi.org/project/ultralytics/8.4.208/)

## GPU와 학습 파일 확인

CUDA는 PyTorch가 NVIDIA GPU로 계산하는 데 사용됩니다. BF16은 이 학습에서 메모리 사용량을 줄이는 16비트 숫자 형식입니다. 아래 명령에서 PyTorch `2.14.1+cu130`, torchvision `0.29.1+cu130`, Ultralytics `8.4.208`, CUDA `13.0`, GPU 이름이 표시되고 BF16 계산이 성공하는지 확인합니다.

```powershell
& $yoloPython -c @'
import torch
import torchvision
import ultralytics

print(torch.__version__, torchvision.__version__, ultralytics.__version__, torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA is unavailable'
assert torch.cuda.is_bf16_supported(), 'BF16 is unavailable'
matrix = torch.ones((16, 16), device='cuda', dtype=torch.bfloat16)
print(torch.cuda.get_device_name(0), (matrix @ matrix)[0, 0].item())
'@

$data = '.\datasets\preprocessed\event_detection_signal_color_80_5_15'
Get-Item "$data\data.yaml", "$data\images\train", "$data\labels\train", "$data\images\val", "$data\labels\val", "$data\images\test", "$data\labels\test"
Get-Item '.\training_results\yolo26s-9class-ver1\weights\last.pt', '.\training_results\yolo26s-4class-FT-v2\weights\best.pt'
```

`nvidia-smi`에서 GPU가 보이고 PyTorch에서 `DLL load failed`가 발생하면 x64 Visual C++ Redistributable을 설치한 뒤 GPU 확인 명령을 다시 실행합니다. [PyTorch Windows FAQ](https://docs.pytorch.org/docs/2.14/notes/windows.html#import-error) · [Microsoft x64 런타임](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170#latest-microsoft-visual-c-redistributable-version)

## 기존 학습 이어서 실행하기

```powershell
& $yoloPython .\ros2_ws\src\team_07\tools\finetune_yolo.py --resume
```

`training_results\yolo26s-9class-ver1\weights\last.pt`를 읽고 같은 실행 폴더에 로그와 가중치를 기록합니다. 콘솔에 `Resuming training ... from epoch ...`가 표시되는지 확인합니다. 예를 들어 10 epoch를 마친 체크포인트로 시작하면 11번째 epoch의 처음부터 진행합니다. 정상 종료 시 검증 성능이 가장 높았던 `best.pt`를 `ros2_ws\src\team_07\models\event_signal_trained.pt`에도 복사합니다. [Ultralytics 학습 재개 안내](https://docs.ultralytics.com/modes/train/#resuming-interrupted-trainings)

이어 학습에는 `last.pt`에 저장된 `train_args`와 optimizer 상태를 사용합니다. 동봉한 `args.yaml`에는 체크포인트와 다른 seed가 적혀 있고, `results.csv`에는 같은 epoch 번호가 여러 번 기록되어 있습니다. 성능 추이를 볼 때 이 중복을 고려합니다.

나중에 PowerShell을 새로 열었다면 작업 폴더로 이동하고 `$yoloPython`을 다시 지정한 뒤 실행합니다. 학습을 마친 `last.pt`에서 optimizer 상태가 제거된 경우에는 새 학습 절차를 사용합니다.

## 처음부터 새로 학습하기

새 실행이 필요할 때는 ZIP을 다른 폴더에 풀고, 그 폴더 안의 기존 실행 이름을 바꿔 보관합니다. 아래 예제는 같은 Windows 가상환경을 사용합니다. `C:\AVSim\yolo-fresh`는 새로 압축을 푼 폴더입니다.

```powershell
Set-Location 'C:\AVSim\yolo-fresh'
Rename-Item -LiteralPath '.\training_results\yolo26s-9class-ver1' -NewName 'yolo26s-9class-ver1-archive'
& $yoloPython .\ros2_ws\src\team_07\tools\finetune_yolo.py
```

옵션 없이 실행하면 `training_results\yolo26s-4class-FT-v2\weights\best.pt`를 초기 가중치로 읽고 새 `training_results\yolo26s-9class-ver1`을 만듭니다. 같은 이름의 실행 폴더가 이미 있으면 기존 결과를 보호하기 위해 학습 시작 전에 멈춥니다.
