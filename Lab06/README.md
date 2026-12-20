# Lab-06 Softmax Classification 오답노트

> Lab-06 Softmax Classification · 실습 코드: [softmax_classification.ipynb](softmax_classification.ipynb)

## 📌 Lab-06 전체 흐름

```python
x_train = torch.FloatTensor([[1, 2, 1, 1], [2, 1, 3, 2], [3, 1, 3, 4], [4, 1, 5, 5],
                             [1, 7, 5, 5], [1, 2, 5, 6], [1, 6, 6, 6], [1, 7, 7, 7]])
y_train = torch.LongTensor([2, 2, 2, 1, 1, 1, 0, 0])   # 정답 번호 (클래스 3개)

class SoftmaxClassifierModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 3)   # 입력 4개 → 클래스 3개
    def forward(self, x):
        return self.linear(x)           # softmax 전 값 z

model = SoftmaxClassifierModel()
optimizer = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(1001):
    z = model(x_train)
    cost = F.cross_entropy(z, y_train)   # softmax + CE 한 번에
    optimizer.zero_grad()
    cost.backward()
    optimizer.step()

prediction = z.argmax(dim=1)            # 제일 큰 칸 = 예측 클래스
```

## 🤔 공부하면서 헷갈렸던 개념

### 1. softmax로 hypothesis가 나오는 과정
```python
z = torch.FloatTensor([1, 2, 3])
hypothesis = F.softmax(z, dim=0)   # tensor([0.0900, 0.2447, 0.6652])
```
- 식: P(class = i) = e^(zᵢ) / Σe^(zⱼ)
- ① 각각 e 씌우기: e¹ = 2.718, e² = 7.389, e³ = 20.086
- ② 전부 더하기: 30.193
- ③ 각각을 합으로 나누기 → 0.0900, 0.2447, 0.6652 (합 1)
- e를 씌우면 항상 양수, 큰 값은 더 크게 벌어짐

### 2. softmax가 L을 수행하나?
- 처음 생각: L 식을 softmax가 계산한다? → ❌
- 실제: softmax → ŷ(예측 확률) 만들기 / L = (1/N) Σ −y log(ŷ) → ŷ로 cost 계산
- Lab05와 같은 구조: (sigmoid → BCE) = (softmax → Cross Entropy)

### 3. y와 ŷ
- 처음 생각: 둘 다 정답값이다? → ❌
- 실제: **y = 정답**, **ŷ(와이 햇) = 예측 확률** (`hypothesis`)
- 처음 생각: ŷ가 음수라서 −를 붙인다? → ❌
- 실제: ŷ는 0~1 양수, **log(ŷ)가 음수** → −log(ŷ)로 양수로

### 4. Cross Entropy 슬라이드의 z, hypothesis, y
```python
z = torch.rand(3, 5, requires_grad=True)   # 가짜 모델 출력 (데이터 3 × 클래스 5)
hypothesis = F.softmax(z, dim=1)           # 행마다 확률
y = torch.randint(5, (3,)).long()          # 가짜 정답 번호, 예: [0, 2, 1]
```
- cost 계산법만 연습하려고 **랜덤으로 만든 재료**
- 실제 학습: z = `x_train.matmul(W) + b`, y = 진짜 정답 `y_train`
- H(P, Q)의 P(정답), Q(예측)는 softmax의 P와 다른 뜻 → L의 이론 버전

### 5. y_one_hot과 scatter_
```python
y_one_hot = torch.zeros_like(hypothesis)       # 같은 모양으로 전부 0
y_one_hot.scatter_(1, y.unsqueeze(1), 1)       # 행별로 y 위치에 1
# y = [0, 2, 1] → [[1,0,0,0,0], [0,0,1,0,0], [0,1,0,0,0]]
```
- `scatter_(방향, 위치, 값)`
  - `1` → 각 행 안에서 칸을 고름
  - `y.unsqueeze(1)` → (3,) → (3, 1). index가 2차원이어야 해서
  - `1` → 넣을 값
- `_` = in-place → y_one_hot이 직접 바뀜
- 왜 필요? hypothesis와 모양을 맞춰 곱해서 **정답 칸만 남기려고**
- 정답 위치는 y가 알려 줌 (모델이 구별하는 게 아님)

### 6. Low-level → High-level
```python
# Low-level
cost = (y_one_hot * -torch.log(F.softmax(z, dim=1))).sum(dim=1).mean()
# 중간
cost = F.nll_loss(F.log_softmax(z, dim=1), y)
# High-level
cost = F.cross_entropy(z, y)
```
- `.sum(dim=1)` = 한 행의 Σ / `.mean()` = 1/N
- low-level = 식 직접 조립, high-level = 완성품 함수
- `F.log_softmax` = `torch.log(F.softmax(...))`와 같지만 짧고 log(0) 문제 없이 안전
- `F.nll_loss` = 정답 칸 log 확률만 뽑아 −, 평균
- `F.cross_entropy` = softmax + one-hot + −log + 정답 칸 + 평균 **전부**
  - **z는 softmax 전 값**, **y는 정답 번호** 그대로
- `F` = `import torch.nn.functional as F`의 별명

### 7. 맞았는지 판단: argmax
```python
prediction = hypothesis.argmax(dim=1)   # 행마다 제일 큰 칸 번호
correct = prediction == y
```
- Lab05의 `>= 0.5` 대신, 클래스가 여러 개라 **제일 큰 것**

## 📝 틀린 퀴즈 5문제 (1차: Q1~5 오답, 2차: Q2 다시 오답)

### Q1. softmax 결과 설명 중 틀린 것
**문제 설정**
```python
z = torch.FloatTensor([1, 2, 3])
hypothesis = F.softmax(z, dim=0)
```
① 세 값의 합은 1이다 ② 세 값은 모두 양수이다 ③ 결과는 [1/6, 2/6, 3/6]이다 ④ 3에 해당하는 값이 가장 크다

**정답: ③**

**풀이**

- 그냥 합(6)으로 나누는 게 아니라 **e를 씌운 뒤** 나눔
- e¹, e², e³ = 2.718, 7.389, 20.086 → 합 30.193
- 결과 [0.09, 0.24, 0.67] ≠ [0.17, 0.33, 0.5]
- ①②④는 모두 맞는 설명

### Q2. 데이터마다 합이 1이 되는 dim (⚠️ 2번 틀림)
**문제 설정**
```python
z = torch.rand(3, 5)   # 데이터 3개 × 클래스 5개
hypothesis = F.softmax(z, dim=?)
```
① dim=0 ② dim=1 ③ dim=3 ④ dim=5

**정답: ② dim=1**

**풀이**

```
         dim=1 방향 →
       클0  클1  클2  클3  클4
데이터0 [ .   .   .   .   . ]   ← 이 한 줄을 묶어서 softmax
데이터1 [ .   .   .   .   . ]
데이터2 [ .   .   .   .   . ]
   ↓ dim=0 방향
```
- dim=0 → 세로로 묶음: "클래스0 칸의 데이터 3개"끼리 합 1 → 의미 없음
- dim=1 → 가로로 묶음: "**데이터 하나의 클래스 5개**"끼리 합 1 ✅
- 요령: shape (3, **5**)에서 dim=1은 두 번째 숫자(클래스 5개)를 묶음
- ③④는 존재하지 않는 dim (2차원 텐서는 0, 1뿐)

### Q3. scatter_ 결과
**문제 설정**
```python
y = torch.LongTensor([0, 2, 1])
y_one_hot = torch.zeros(3, 3)
y_one_hot.scatter_(1, y.unsqueeze(1), 1)
```
① [[1,0,0],[0,0,1],[0,1,0]] ② [[0,2,1],[0,2,1],[0,2,1]] ③ [[1,0,0],[0,1,0],[0,0,1]] ④ 전부 0

**정답: ①**

**풀이**

- 행0 → y[0]=0 → 0번 칸에 1 → [1,0,0]
- 행1 → y[1]=2 → 2번 칸에 1 → [0,0,1]
- 행2 → y[2]=1 → 1번 칸에 1 → [0,1,0]
- ③은 y를 무시한 대각선 / ④는 `_`(in-place)라 직접 바뀌므로 틀림

### Q4. 데이터 하나의 cross entropy loss
**문제 설정**
```python
y_hat = [0.2, 0.5, 0.3]   # 클래스 0, 1, 2 확률
y     = 1                 # 정답 클래스
```
① −log(0.2) ② −log(0.5) ③ −(log 0.2 + log 0.5 + log 0.3) ④ −log(0.3)

**정답: ② −log(0.5) ≈ 0.69**

**풀이**

- y=1 → one-hot [0, 1, 0]
- −Σ y log(ŷ) = −(0×log0.2 + **1×log0.5** + 0×log0.3) = −log(0.5)
- **정답 칸 확률에만 −log** → ③처럼 다 더하지 않음

### Q5. F.cross_entropy 올바른 사용
**문제 설정**
```python
z = x_train.matmul(W) + b              # softmax 전 값
y_train = torch.LongTensor([2, 2, 1, 0])
```
① `F.cross_entropy(F.softmax(z, dim=1), y_train)` ② `F.cross_entropy(z, y_one_hot)` ③ `F.cross_entropy(z, y_train)` ④ `F.cross_entropy(y_train, z)`

**정답: ③**

**풀이**

- cross_entropy가 안에서 **softmax까지** 함 → ①은 softmax 두 번
- 안에서 **정답 칸 뽑기**까지 함 → one-hot을 만들 필요 없이 정답 번호를 그대로 넣음 (②는 one-hot이 float이면 같은 값이 나오지만, 기본 사용법은 ③)
- 순서는 **(예측, 정답)** → ④❌

## 🎯 남은 약점
- **softmax의 dim**: (데이터, 클래스)일 때 dim=1 (2번 틀림)
- softmax는 e를 씌우고 나눈다 (그냥 비율 아님)
- Cross Entropy = **정답 칸 확률에만** −log
- `F.cross_entropy`에는 softmax 전 z, 정답 번호 y