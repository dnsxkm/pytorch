# Lab-02 선형회귀 오답노트

> Lab-02 Linear Regression

## Lab-02 전체 흐름

```py
x_train = torch.FloatTensor([[1], [2], [3]])
y_train = torch.FloatTensor([[2], [4], [6]])

W = torch.zeros(1, requires_grad=True)   # 학습할 텐서
b = torch.zeros(1, requires_grad=True)

optimizer = optim.SGD([W, b], lr=0.01)   # 학습 설정 (루프 밖에서 한 번)

for epoch in range(1000):
    hypothesis = x_train * W + b                        # 예측
    cost = torch.mean((hypothesis - y_train) ** 2)      # 오차 (MSE)

    optimizer.zero_grad()   # 1. 기울기 비우기
    cost.backward()         # 2. 기울기 계산 (미분)
    optimizer.step()        # 3. W, b 업데이트
```

## 공부하면서 헷갈렸던 개념

### 1. Gradient Descent의 뜻

- 처음 생각: "그래디언트 후손"? → ❌
- descent = **하강, 내려가기** → **경사 하강법**
- 비유: 눈을 가리고 산에서 발밑 기울기를 느끼며 내리막으로 한 걸음씩 내려가기
  - 산의 높이 = cost
  - 한 걸음 = `optimizer.step()`

### 2. W, b는 0 이상이어야 하나?

- ❌ 범위 제한 없음. 음수, 소수 모두 가능
- `torch.zeros(1, requires_grad=True)`의 0은 그냥 **출발점**
- `requires_grad=True`가 붙은 텐서만 미분(학습) 대상이 됨

### 3. optim.SGD([W, b], lr=0.01)의 역할

- 경사 하강법을 하기 전에 **설정**하는 줄
  - `[W, b]`: 어떤 텐서를 고칠지
  - `lr`: 학습률, 한 걸음의 크기 (너무 크면 튀고, 너무 작으면 느림)
  - `SGD`: 어떤 방식으로 고칠지 (가장 기본 방식, 이외에 Adam 등)
- 설정은 루프 밖에서 한 번, 실제 업데이트는 루프 안의 `step()`이 매번

### 4. 왜 cost를 W로 미분하나?

- **W를 어느 방향으로 움직여야 cost가 줄어드는지** 알기 위해
  - 미분값 < 0 → W를 늘리면 cost 감소 → W **증가**
  - 미분값 > 0 → W를 늘리면 cost 증가 → W **감소**
  - 미분값 = 0 → 최저점 도착
- 그래서 업데이트 공식은 기울기의 **반대 방향**: `W = W − lr × 기울기`
- b도 같은 이유로 b로 미분해서 따로 업데이트

### 5. 학습 루프 세 줄의 역할

| 코드 | 역할 | 아래 오답 문제의 숫자 |
|---|---|---|
| `optimizer.zero_grad()` | 기울기 비우기 | `W.grad = 0` |
| `cost.backward()` | 기울기 계산 (미분 자동) | `W.grad = −18.67` |
| `optimizer.step()` | W, b 업데이트 | `W = 0 − 0.01 × (−18.67) = 0.19` |

- 요약: **비우고 → 계산하고 → 고치기**
- `zero_grad()`가 필요한 이유: `backward()`는 기울기를 덮어쓰지 않고 **기존 값에 더함**. 안 비우면 지난 반복 값이 쌓임
- 값이 실제로 바뀌는 건 `step()`뿐

### 6. W = torch.zeros(1, requires_grad=True) 뜯어보기

```py
W = torch.zeros(1, requires_grad=True)   # tensor([0.], requires_grad=True)
b = torch.zeros(1, requires_grad=True)
```

**① 왜 zeros로 시작하나?**

- 특별한 이유 없음, **가장 단순한 출발점**
- 경사 하강법은 어디서 시작하든 cost가 줄어드는 쪽으로 찾아감
- 단, 층이 많은 신경망에서는 전부 0이면 학습이 잘 안 돼서 **랜덤 값**으로 시작함 → Lab-09-2 Weight Initialization

**② 1은 무슨 의미?**

- **shape** → 원소 1개짜리 1차원 텐서 `tensor([0.])`
- y = Wx + b에서 입력 x가 하나뿐이라 W도 숫자 하나면 충분
- 입력이 여러 개면 shape가 커짐: `torch.zeros((3, 1))` → Lab-04-1 다변수 선형회귀

**③ requires_grad=True는 꼭 써야 하나?**

- ✅ 필수. 붙여야 PyTorch가 계산 과정을 기록함
- 기록이 있어야 `backward()`가 미분해서 `W.grad`를 채움
- 안 붙이면 `W.grad`가 비어 있음 → `step()`이 W를 못 고침
- `x_train`, `y_train`은 고칠 대상이 아니라 **데이터**라서 안 붙임

## 틀린 퀴즈 1문제

### ❌ 오답: 한 번 step한 뒤의 W 값

```py
x_train = [[1], [2], [3]]
y_train = [[2], [4], [6]]
W = 0, b = 0
optimizer = optim.SGD([W, b], lr=0.01)
# 한 번 step()하면 W는?
# 힌트: ∂cost/∂W = mean(2 × (hypothesis − y) × x)
```

- 정답: **약 0.19**

**풀이**

1. 오차 구하기: hypothesis = [0, 0, 0] → h − y = **[−2, −4, −6]**
2. 기울기 구하기: 2 × (h − y) × x
   - x=1: 2 × (−2) × 1 = −4
   - x=2: 2 × (−4) × 2 = −16
   - x=3: 2 × (−6) × 3 = −36
   - 평균: −56 ÷ 3 ≈ **−18.67** ← 이게 `W.grad`
3. step() 적용: W = 0 − 0.01 × (−18.67) ≈ **0.19**

- 핵심: 기울기가 음수 → W가 **커지는** 방향으로 이동 → 정답 W = 2 쪽으로 한 걸음 다가감

## 남은 약점

- 기울기를 손으로 계산하는 과정 (미분 → 평균 → step 공식 적용)
