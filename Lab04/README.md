# Lab-04 다변수 선형회귀 & 데이터 불러오기 오답노트

> Lab-04-1 Multivariable Linear Regression, Lab-04-2 Loading Data · 실습 코드: [dataset_dataloader.ipynb](dataset_dataloader.ipynb)

## Lab-04 전체 흐름

```python
# 1. Dataset: 데이터 개수와 i번째 데이터를 알려 주는 틀
class CustomDataset(Dataset):
    def __init__(self):
        self.x_data = [[73, 80, 75], [93, 88, 93], [89, 91, 90],
                       [96, 98, 100], [73, 66, 70]]
        self.y_data = [[152], [185], [180], [196], [142]]
    def __len__(self):
        return len(self.x_data)            # 데이터 개수: 5
    def __getitem__(self, idx):
        x = torch.FloatTensor(self.x_data[idx])
        y = torch.FloatTensor(self.y_data[idx])
        return x, y                        # idx번째 데이터 하나

dataset = CustomDataset()
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

# 2. 모델: nn.Linear가 W(3→1), b를 만들어 줌
class MultivariateLinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)      # 입력 3개, 출력 1개
    def forward(self, x):
        return self.linear(x)              # x @ W + b

model = MultivariateLinearRegressionModel()
optimizer = optim.SGD(model.parameters(), lr=1e-5)

# 3. 학습: epoch마다 미니배치 단위로 업데이트
for epoch in range(20):
    for batch_idx, samples in enumerate(dataloader):
        x_train, y_train = samples
        prediction = model(x_train)                 # forward 자동 실행
        cost = F.mse_loss(prediction, y_train)

        optimizer.zero_grad()
        cost.backward()
        optimizer.step()
```

## 공부하면서 헷갈렸던 개념

### 1. nn.Module, F.mse_loss는 뭐 하는 건가?
```python
# 직접 짠 버전 (Lab02~03 방식)
W = torch.zeros((3, 1), requires_grad=True)
b = torch.zeros(1, requires_grad=True)
hypothesis = x_train.matmul(W) + b
cost = torch.mean((hypothesis - y_train) ** 2)

# PyTorch 도구 버전 (Lab04부터)
self.linear = nn.Linear(3, 1)        # W, b를 알아서 만듦
hypothesis = model(x_train)          # forward()가 x @ W + b 계산
cost = F.mse_loss(hypothesis, y_train)
```
- 처음 생각: 새로운 걸 배우는 건가? → ❌
- 실제: **직접 타이핑하던 W, b, hypothesis, cost를 PyTorch 부품으로 바꾼 것**. 하는 일은 똑같음
  - `nn.Module` 상속 → 내 모델 틀
  - `__init__` → 부품 준비 (`nn.Linear(입력 수, 출력 수)`)
  - `forward` → 예측 계산. `model(x)`라고 부르면 자동 실행
  - `F.mse_loss` → `torch.mean((h - y) ** 2)`와 같음. `F.l1_loss` 등으로 쉽게 교체 가능
- 학습 루프의 `zero_grad()`, `backward()`, `step()`은 그대로

### 2. shuffle=True면 epoch마다 뭐가 바뀌나?
데이터 A, B, C, D, E / `batch_size=2, shuffle=True`
```
epoch 1: [C, A] [E, B] [D]
epoch 2: [B, D] [A, C] [E]
epoch 3: [E, A] [D, B] [C]
```
- 처음 생각: 데이터 값이 랜덤으로 바뀐다? → ❌
- 실제: **순서와 묶음만** 섞임. 매 epoch마다 5개 전부 한 번씩 보는 건 같음
- 이유: 모델이 데이터 순서를 외우지 않게 하려고
- `shuffle=False`면 매번 [A, B] [C, D] [E]

## 틀린 퀴즈 2문제

### Q1. (Lab04-1) nn.Module 모델의 optimizer 코드
**문제 설정**
```python
class MultivariateLinearRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 1)
    def forward(self, x):
        return self.linear(x)

model = MultivariateLinearRegressionModel()
optimizer = ???   # 맞는 코드는?
```
- ① `optim.SGD([W, b], lr=1e-5)`
- ② `optim.SGD(model.parameters(), lr=1e-5)`
- ③ `optim.SGD(model, lr=1e-5)`
- ④ `optim.SGD(model.forward, lr=1e-5)`

**정답: ②**

**이유**
- optimizer는 "**고칠 값들의 목록**"을 받아야 함
- Lab02~03처럼 W, b를 직접 만들면 `[W, b]`를 넘김
- `nn.Linear`를 쓰면 W, b가 **모델 안에 숨어 있어서** 변수 이름이 없음
- `model.parameters()`가 모델 안의 학습할 값(W, b)을 전부 모아서 넘겨 줌
```python
print(list(model.parameters()))
# [W: shape (1, 3), b: shape (1,)]
```
- ① 이 코드엔 W, b라는 변수가 없음 / ③ 모델 자체가 아니라 값 목록을 줘야 함 / ④ forward는 예측 함수일 뿐

### Q2. (Lab04-2) 한 epoch에 배치를 몇 번 꺼내나?
**문제 설정**
```python
# dataset에는 데이터가 5개 있음 (len(dataset) == 5)
dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
```
① 2번 ② 2.5번 ③ 3번 ④ 5번

**정답: ③ 3번**

**풀이**
- epoch 1번 = 데이터 5개를 **전부 한 바퀴**
- 2개씩 꺼내면 [2개] [2개] [1개] → 3번
- 남는 1개도 버리지 않고 마지막 배치로 사용
- 공식: **올림(데이터 수 ÷ batch_size)** = 올림(5 ÷ 2) = 3
- 자투리를 버리려면 `DataLoader(..., drop_last=True)` → 2번

**응용:** epoch 20번이면 `optimizer.step()`은 3 × 20 = **60번** 실행 (배치마다 한 번씩 업데이트)

## 남은 약점
- `nn.Linear`를 쓰면 W, b가 모델 안으로 들어간다는 것 → optimizer에는 `model.parameters()`
- 배치 개수 계산 시 **마지막 자투리 배치**까지 세기