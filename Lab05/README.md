# Lab-05 로지스틱 회귀 오답노트

## 🤔 공부하면서 헷갈렸던 개념

### 1. 경사 하강법 식의 기호
```
W := W − α × ∂cost(W) / ∂W
```
- 처음 생각: `W -= ∂ * (∂/∂W) * cost(W)` → ❌ 맨 앞은 ∂가 아님
- 실제:
  - **α** = learning rate (`lr`)
  - **∂cost/∂W** = cost를 W로 미분한 기울기 (분수가 아니라 한 덩어리 표기). 코드에선 `W.grad`
  - **∂** = 편미분. cost는 W, b 둘에 따라 바뀌어서, b는 고정하고 W만 움직인 기울기라는 뜻
- 로지스틱 회귀도 업데이트 식은 선형회귀와 똑같음. cost만 BCE로 바뀜

### 2. 수식은 WᵀX인데 코드는 왜 + b?
```python
hypothesis = torch.sigmoid(x_train.matmul(W) + b)
```
- 처음 생각: 수식에 없는 b가 왜 코드에 있지? → ❌
- 실제: 수식은 **b를 W 안에 숨긴 것**
  - X = [x₁, x₂, 1], W = [w₁, w₂, b] → WᵀX = w₁x₁ + w₂x₂ + b
  - 코드는 W, b를 따로 만들어서 `+ b`를 직접 씀. 결과 같음

### 3. torch.exp vs torch.sigmoid
```python
h1 = 1 / (1 + torch.exp(-(x_train.matmul(W) + b)))   # 공식 그대로
h2 = torch.sigmoid(x_train.matmul(W) + b)             # 같은 결과
```
- `torch.exp(x)` = eˣ
- 실제로는 **torch.sigmoid가 더 나음**: 짧고, 실수 없고, 값이 극단적일 때도 안전
- sigmoid에는 `xW + b`만 넣으면 됨. −와 exp는 내부에서 처리

### 4. BCE cost 식
```python
losses = -(y_train * torch.log(hypothesis) +
           (1 - y_train) * torch.log(1 - hypothesis))
cost = losses.mean()
# = F.binary_cross_entropy(hypothesis, y_train)
```
- 처음 생각: 괄호를 잘못 봐서 식이 헷갈림 → −는 **두 항 전체**를 감쌈: `−(앞 항 + 뒤 항)`
- y = 1 → 뒤 항 사라짐 → `−log(H)` / y = 0 → 앞 항 사라짐 → `−log(1−H)`
- **왜 −?** 0~1 사이 값의 log는 음수(log(0.5) = −0.69). −를 붙여야 "틀릴수록 cost가 크다"
- `.mean()` = 식의 (1/m)Σ
- W, b = 0이면 H = 0.5 → cost = −log(0.5) = **0.6931**
- 강의 순서: `[0]`으로 하나만 계산 → 전체 6개 → `.mean()`

### 5. Evaluation은 뭘 예측한 건가?
- 당뇨병 데이터: 환자당 수치 8개(x) → 당뇨병이면 1(y)
- `hypothesis` = 학습 끝난 W, b로 계산한 **"당뇨병일 확률"**
- 학습 루프의 첫 줄과 같은 식인데, cost/backward/step 없이 **예측만** 함
- 확률 → `>= 0.5`로 0/1 예측 → 정답과 비교 → 정확도

### 6. nn.Linear(8, 1)과 model(x_train)
- `nn.Linear(입력 수, 출력 수)` → 안에 W(8개), b(1개)를 만드는 xW + b 계산기
- `model(x_train)`에 y가 없는 이유: 예측은 **문제(x)만** 보고 함. 정답(y)은 cost 계산 때 사용
- `forward` = 계산 순서표 (x → linear → sigmoid). `model(x)`라고 부르면 자동 실행

### 7. torch.manual_seed(1)
- 랜덤(W 초기값, shuffle 등)을 **매번 같게** 고정
- 강의 결과와 비교 가능, 코드 수정 효과를 정확히 확인 가능
- 숫자 1은 의미 없음

## 📝 틀린 퀴즈
(결과 받으면 추가)

## 🎯 남은 약점
- BCE 식의 괄호 구조와 y=0/1일 때 어느 항이 남는지
- 수식 표기(∂, α, WᵀX)를 코드와 연결하기