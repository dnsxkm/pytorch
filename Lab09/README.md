# Lab-09 ReLU · Weight Initialization · Dropout · Batch Normalization

깊은 신경망을 잘 학습시키는 방법 4가지를 MNIST로 실습했다.

## 파일
| 파일 | 내용 |
|---|---|
| `mnist_nn.ipynb` | 9-1 ReLU를 쓴 3층 모델 |
| `mnist_nn_xavier.ipynb` | 9-2 Xavier 초기화 |
| `mnist_nn_dropout.ipynb` | 9-3 Dropout (5층, p=0.3) |
| `mnist_batchnorm.ipynb` | 9-4 Batch Normalization 유무 비교 |

## 결과
| 실습 | 구조 | epoch | 마지막 cost | 테스트 정확도 |
|---|---|---|---|---|
| 9-1 ReLU | 784-256-256-10 | 15 | 0.0087 | 97.83% |
| 9-2 Xavier | 784-256-256-10 | 15 | 0.0083 | 98.10% |
| 9-3 Dropout | 784-512-512-512-512-10 | 15 | 0.0424 | 98.09% |
| 9-4 BN 있음 | 784-32-32-10 | 10 | 0.0576 | 96.90% |
| 9-4 BN 없음 | 784-32-32-10 | 10 | 0.0914 | 96.26% |

## 핵심 정리

### 9-1 ReLU
- `max(0, x)`: 음수는 0, 양수는 그대로
- sigmoid는 기울기가 최대 1/4이라 깊은 모델에서 gradient vanishing이 생기기 쉽다. ReLU는 양수일 때 기울기가 1이다

### 9-2 Weight Initialization
- 학습 전에 W의 시작값을 층 크기에 맞게 정한다
- Xavier는 sigmoid/tanh, He는 ReLU와 잘 맞는다

```python
torch.nn.init.xavier_uniform_(linear1.weight)
```

### 9-3 Dropout
- 학습할 때 뉴런을 p 비율만큼 랜덤으로 꺼서 과적합을 줄인다
- 테스트할 때는 모든 뉴런을 쓴다
- 마지막 출력층 뒤에는 넣지 않는다

```python
torch.nn.Sequential(linear1, relu, dropout, ..., linear5)
```

### 9-4 Batch Normalization
- 층에서 나온 값을 배치 단위로 정규화한 뒤, 학습되는 γ, β로 크기와 위치를 조절한다
- BN 모델은 2 epoch, 일반 모델은 6 epoch에 정확도 95.84%에 도달했다

```python
torch.nn.Sequential(torch.nn.Linear(784, 32), torch.nn.BatchNorm1d(32), relu, ...)
```

### train / eval 모드
| | Dropout | BatchNorm |
|---|---|---|
| `model.train()` | 켜짐 | 현재 배치의 평균, 분산 사용 |
| `model.eval()` | 꺼짐 | 학습 중 모아 둔 평균, 분산 사용 |

## 배운 점
- ReLU와 초기화는 같이 쓴다. 하나는 함수, 하나는 W의 시작값을 고친다
- 초기화는 학습의 출발을 돕고, 과적합을 막는 건 Dropout이다
- Dropout의 `p`는 쓰는 비율이 아니라 끄는 비율이다
- `BatchNorm1d`에는 바로 앞 Linear의 출력 개수를 넣는다