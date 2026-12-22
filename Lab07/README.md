# Lab-07 학습 요령(Tips) & MNIST

모델을 잘 학습시키는 요령을 정리하고, softmax 분류로 손글씨 숫자(MNIST)를 맞히는 실습을 했습니다.

## 파일

| 파일 | 내용 |
|---|---|
| `training_tips.ipynb` | Lab-07-1: Train/Test 분리, Learning rate, 데이터 전처리 |
| `mnist.ipynb` | Lab-07-2: MNIST 손글씨 숫자 분류 |

## 결과

| 데이터 | 모델 | 설정 | Test 정확도 |
|---|---|---|---|
| MNIST | `nn.Linear(784, 10)` | SGD, lr=0.1, batch 100, 15 epoch | **90.72%** |

## 실행 방법

```bash
pip install torch torchvision matplotlib
```

노트북을 위에서부터 순서대로 실행합니다. MNIST 데이터는 첫 실행 때 `MNIST_data/`에 자동으로 다운로드되며, 저장소에는 포함하지 않습니다.

## 핵심 정리

### 7-1. 학습 요령

- **Training set**으로 W, b를 학습하고, **Test set**은 채점에만 사용한다.
- **MLE**: 데이터를 가장 잘 설명하는 값을 찾는 것. −log를 붙이면 cost 최소화와 같다.
- **표준화**: `(x - mu) / sigma`로 feature마다 크기를 맞춰 학습을 안정시킨다.

| 증상 | 문제 | 할 일 |
|---|---|---|
| cost가 폭발 | lr이 너무 큼 | lr 줄이기 |
| cost가 거의 안 줄어듦 | lr이 너무 작음 | lr 키우기 |
| Train 낮음, Test 낮음 | 학습 부족 | 모델을 더 깊고 넓게 |
| Train 높음, Test 낮음 | 과적합 | Regularization, 데이터 늘리기 |

### 7-2. MNIST

1. 28×28 이미지를 784개 숫자로 펼친다: `X.view(-1, 28 * 28)`
2. `nn.Linear(784, 10)`으로 숫자 10개의 점수를 구한다.
3. `CrossEntropyLoss`로 학습한다. (softmax 포함)
4. `torch.no_grad()` 안에서 테스트 정확도를 구한다.

60,000장 ÷ batch 100 = **600 iteration = 1 epoch**

## 헷갈렸던 개념

- **`mean(dim=0)`**: 전체 평균이 아니라 열마다의 평균이다. (5, 3) → (3,)
- **`len(data_loader)`**: 사진 수(60,000)가 아니라 묶음 수(600)이다.
- **학습률과 과적합**: 과적합이면 학습률보다 Regularization을 먼저 본다.
- **Regularization과 Normalization**: 앞은 과적합을 줄이는 규제, 뒤는 값의 크기를 맞추는 것이다.
- **표준화한 x'**: 학습 전에 한 번만 계산하며, 학습 중에 바뀌지 않는다.
- **`/ 255`**: `mnist_test.data`는 0~255 값이라, 학습 때의 `ToTensor()`처럼 0~1로 맞춰야 한다.

## 틀린 퀴즈

1. **cost가 1.28 → 976950으로 커지면?** → 발산이므로 learning rate를 줄인다.
2. **(5, 3) 텐서의 `mean(dim=0)` shape는?** → dim=0 자리인 5가 사라져 (3,)
3. **과적합 해결책이 아닌 것은?** → 모델을 더 깊고 넓게 만들기
4. **MLE와 cost의 관계는?** → 가능도 최대화에 −log를 붙이면 cost 최소화
5. **Train 52%, Test 51%라면?** → 학습 부족이므로 모델을 키운다.

## 다음에 할 것

- [ ] 같은 모델을 Fashion-MNIST로 학습해 정확도 비교하기