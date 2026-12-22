# PyTorch 공부 기록

대학원 준비로 [모두를 위한 딥러닝 시즌2 (PyTorch)](https://deeplearningzerotoall.github.io/season2/lec_pytorch.html)를 들으며 공부한 내용을 기록하는 저장소입니다.

강의 번호별 폴더에 오답노트와 실습 코드를 함께 모읍니다. Lab-01-1, Lab-01-2처럼 나뉜 강의도 `Lab01` 폴더 하나에 넣습니다.

```text
pytorch/
├── Lab01/
│   ├── README.md              # 오답노트 (헷갈렸던 개념, 틀린 퀴즈)
│   └── tensor_manipulation.py # 실습 코드 (예시)
├── Lab02/
│   ├── README.md
│   └── linear_regression.py
└── ...
```

## PyTorch 설치

### 1. 가상환경 만들기

Python 3.11 이상이 필요합니다 (PyTorch 최신 안정 버전 기준).

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows PowerShell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

conda를 쓴다면:

```bash
conda create -n pytorch python=3.12 -y
conda activate pytorch
```

### 2. PyTorch 설치

```bash
# macOS (Apple Silicon은 MPS 가속 포함)
pip install torch torchvision

# Windows / Linux, CPU만 사용
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

NVIDIA GPU(CUDA)를 쓴다면 [공식 설치 페이지](https://pytorch.org/get-started/locally/)에서 OS와 CUDA 버전을 고르고, 나온 명령어를 그대로 실행합니다.

### 3. 설치 확인

```python
import torch

print(torch.__version__)
print(torch.cuda.is_available())           # NVIDIA GPU
print(torch.backends.mps.is_available())   # Apple Silicon GPU

x = torch.rand(2, 3)
print(x.shape)                             # torch.Size([2, 3])
```

VS Code에서는 `Cmd/Ctrl + Shift + P` → **Python: Select Interpreter**에서 위에서 만든 환경을 고릅니다.

## 공부 기록

| 날짜 | 공부한 내용 | 폴더 |
|---|---|---|
| 2026-12-18 (금) | Lab-01 Tensor Manipulation 1, 2 | [Lab01](Lab01) |
| 2026-12-19 (토) | Lab-02 Linear Regression, Lab-03 Deeper Look at GD | [Lab02](Lab02), [Lab03](Lab03) |
| 2026-12-20 (일) | Lab-04 Multivariable Linear Regression, Loading Data, Lab-05 Logistic Regression, Lab-06 Softmax Classification | [Lab04](Lab04), [Lab05](Lab05), [Lab06](Lab06) |
| 2026-12-22 (화) | Lab-07-1 Tips, Lab-07-2 MNIST Introduction, Lab-08-1 Perceptron, Lab-08-2 Multi Layer Perceptron | [Lab07](Lab07), [Lab08](Lab08) |

<!-- 새 기록은 위 표 맨 아래에 한 줄씩 추가
| 2026-12-00 (요일) | Lab-00 제목 | [Lab00](Lab00) |
-->

### 실습 코드 올리는 방법

1. VS Code에서 해당 Lab 폴더에 파일을 만들어 실습합니다 (`.py`, `.ipynb` 모두 가능).
2. 위 공부 기록 표에 한 줄을 추가하고, 아래 진도에서 끝낸 강의를 `[x]`로 바꿉니다.
3. 터미널에서 커밋하고 올립니다.

```bash
git add Lab03 README.md
git commit -m "Lab03 경사 하강법 실습"
git push
```

데이터셋(`data/`, `MNIST_data/`)과 학습된 모델(`*.pt`, `*.pth`), 강의 PDF는 `.gitignore`에 있어서 올라가지 않습니다.

## 진도

### PART 1. 머신러닝과 PyTorch 기초

- [x] Lab-01-1 Tensor Manipulation 1
- [x] Lab-01-2 Tensor Manipulation 2
- [x] Lab-02 Linear Regression
- [x] Lab-03 Deeper Look at GD
- [x] Lab-04-1 Multivariable Linear Regression
- [x] Lab-04-2 Loading Data
- [x] Lab-05 Logistic Regression
- [x] Lab-06 Softmax Classification

### PART 2. 신경망

- [x] Lab-07-1 Tips
- [x] Lab-07-2 MNIST Introduction
- [x] Lab-08-1 Perceptron
- [x] Lab-08-2 Multi Layer Perceptron
- [ ] Lab-09-1 ReLU
- [ ] Lab-09-2 Weight Initialization
- [ ] Lab-09-3 Dropout
- [ ] Lab-09-4 Batch Normalization

### PART 3. CNN

- [ ] Lab-10-0 Convolution Neural Network Intro
- [ ] Lab-10-1 Convolution
- [ ] Lab-10-2 MNIST CNN
- [ ] Lab-10-3 Visdom
- [ ] Lab-10-4-1 ImageFolder 1
- [ ] Lab-10-4-2 ImageFolder 2
- [ ] Lab-10-5 Advanced CNN (VGG)
- [ ] Lab-10-6-1 Advanced CNN (ResNet-1)
- [ ] Lab-10-6-2 Advanced CNN (ResNet-2)
- [ ] Lab-10-7 Next Step of CNN

### PART 4. RNN

- [ ] Lab-11-0 RNN Intro
- [ ] Lab-11-1 RNN Basics
- [ ] Lab-11-2 RNN hihello and charseq
- [ ] Lab-11-3 Long Sequence
- [ ] Lab-11-4 RNN Timeseries
- [ ] Lab-11-5 RNN Seq2Seq
- [ ] Lab-11-6 PackedSequence

## 참고 자료

- 강의: [모두를 위한 딥러닝 시즌2](https://deeplearningzerotoall.github.io/season2/lec_pytorch.html)
- 강의 코드: [deeplearningzerotoall/PyTorch](https://github.com/deeplearningzerotoall/PyTorch)
- [PyTorch 공식 문서](https://pytorch.org/docs/stable/index.html)
