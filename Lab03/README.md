# Lab-03 경사 하강법 정리노트

> Lab-03 Deeper Look at GD · 실습 코드: [gradient_descent.ipynb](gradient_descent.ipynb)

## Lab-03 전체 흐름

```py
x_train = torch.FloatTensor([[1], [2], [3]])
y_train = torch.FloatTensor([[1], [2], [3]])

W = torch.zeros(1)   # b 없이 W만 사용 (더 단순한 모델)
lr = 0.1

for epoch in range(11):
    hypothesis = x_train * W
    cost = torch.mean((hypothesis - y_train) ** 2)

    # 기울기를 직접 계산
    gradient = torch.sum((W * x_train - y_train) * x_train)
    W -= lr * gradient   # W = W − lr × 기울기
```

## 핵심 개념

### 1. 더 단순한 가설: H(x) = Wx

- Lab02와 달리 b를 빼고 W 하나만 학습
- 데이터가 y = x라서 정답은 **W = 1**

### 2. Cost 함수는 밥그릇 모양

- `cost(W) = mean((Wx − y)²)`
- W = 1에서 cost = 0 (최저점)
- W = 0, W = 2 모두 cost ≈ 4.67 → W = 1 기준 **양쪽 대칭**
- 경사 하강법 = 밥그릇 바닥을 향해 굴러 내려가기

### 3. 기울기 공식

- `∇W = (2/m) × Σ(Wx − y)x` (m = 데이터 개수)
- 기울기 < 0 → W 증가 / 기울기 > 0 → W 감소 / 기울기 = 0 → 최저점
- 업데이트: `W = W − lr × ∇W`

### 4. 직접 계산 vs torch.optim

| 직접 계산 | torch.optim |
|---|---|
| `gradient = ...` 손으로 공식 작성 | `cost.backward()`가 자동 미분 |
| `W -= lr * gradient` | `optimizer.step()` |
| `requires_grad` 불필요 | `requires_grad=True` 필수 |

- 두 방법은 같은 일을 함. 실제로는 torch.optim을 씀
- Lab03은 Lab02의 `backward()`, `step()`이 **속에서 뭘 하는지** 보여 주는 Lab

## 퀴즈 복습 (6/6 정답)

**공통 설정**

```py
x_train = [[1], [2], [3]]
y_train = [[1], [2], [3]]
hypothesis = x_train * W          # b 없음
cost = mean((hypothesis - y)²)
∇W = (2/m) × Σ(Wx − y)x            # m = 3
W = W − lr × ∇W
```

| 문제 | 정답 | 풀이 |
|---|---|---|
| W = 1일 때 cost | **0** | h = [1, 2, 3] = y → 오차 0 |
| W = 0일 때 cost | **4.67** | 오차 −1, −2, −3 → 제곱 1, 4, 9 → 14 ÷ 3 |
| W = 2일 때 cost | **4.67** | 오차 1, 2, 3 → 제곱 1, 4, 9 → 14 ÷ 3 (대칭) |
| W = 0일 때 ∇W | **−9.33** | (Wx−y)x = −1, −4, −9 → 합 −14 → (2/3) × (−14) |
| W = 0, lr = 0.1로 한 번 업데이트 후 W | **0.93** | 0 − 0.1 × (−9.33) → W = 1 쪽으로 크게 다가감 |
| W = 2일 때 ∇W | **9.33** | (Wx−y)x = 1, 4, 9 → 합 14 → (2/3) × 14. 양수라서 W 감소 |

## 남은 약점

- 없음. Lab02에서 틀렸던 기울기 손계산도 이번엔 모두 정답
