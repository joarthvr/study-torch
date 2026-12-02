"""

[핵심 정리]
1. 특성이 3개이면 데이터 모양은 (데이터 수, 특성 수) = (10, 3)이다.
     x를 "특성별로" 적으면 (3, 10)이 되므로 .T(전치)로 뒤집는다.
     unsqueeze(1)은 특성이 1개일 때 (N,) -> (N, 1)로 만드는 용도다.
2. nn.Linear(입력 특성 수, 출력 특성 수): 첫 층의 입력은 특성 수(3)와 같아야 한다.
     다음 층의 입력은 이전 층의 출력과 같아야 한다.
         3 -> 5 -> 4 -> 3 -> 2 -> 1
3. 특성이 여러 개일 때 y = wx + b는 행렬 곱이다.
     h = w1*x1 + w2*x2 + w3*x3 + b
4. 표준화는 특성별(열별)로 한다. dim=0: 데이터 방향으로 평균, 표준편차를 구한다.
     특성마다 크기가 다르기 때문이다. (1~10, 1.0~1.6, 0~9)
5. 한계: 활성화 함수(ReLU 등) 없이 Linear만 쌓으면 아무리 깊어도 Linear 하나와 같다.
     깊게 쌓는 의미가 생기려면 층 사이에 nn.ReLU()를 넣는다. (다음 단원)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
EPOCHS = 170

#! 1. Data --------------------------------------------------------

# shape (3, 10)
x = np.array(
    [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.5, 1.4, 1.3],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ]
)
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

x = torch.FloatTensor(x).T.to(DEVICE)  # (3, 10) -> (10, 3)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)  # (10,) -> (10, 1)
print(x.shape, y.shape)  # torch.Size([10, 3]) torch.Size([10, 1])

# 예측할 값: [[10, 1.3, 0]]  (정답은 10)
#! --------------- standard scaler ----------------------------
# 예측할 때 다시 써야 하므로 평균과 표준편차를 변수로 남겨 둔다.
x_mean = torch.mean(x, dim=0)  # (3,) 특성별 평균 [5.5, 1.33, 4.5]
# torch.std는 n-1로 나눈다(표본 표준편차). sklearn StandardScaler는 n으로 나눈다.
x_std = torch.std(x, dim=0)  # (3,) 특성별 표준편차 [3.03, 0.19, 3.03]
x = (x - x_mean) / x_std  # 특성별로 평균 0, 표준편차 1
print("scaled x 평균: ", x.mean(dim=0).tolist())  # 거의 0
print("scaled x 표준편차: ", x.std(dim=0).tolist())  # 1

#! 2. 모델 구성 ---------------------------------------------------------

# keras: Dense(5, input_dim=3) -> Dense(4) -> ...
model = nn.Sequential(
    nn.Linear(3, 5),  # 입력 특성 3 -> 출력 5
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),  # 마지막은 y의 특성 수(1)
).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
optimizer = optim.SGD(model.parameters(), lr=0.02)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    optimizer.zero_grad()

    # (1) 순전파: 모든 층을 차례로 통과한 최종 예측값
    #     (첫 층만 보면 h = w1*x1 + w2*x2 + w3*x3 + b)
    hypothesis = model(x)

    loss = criterion(hypothesis, y)  # ? (2) loss = mse() 시그마(y-hypothesis) ^ 2 /n

    loss.backward()  # ? (3) 기울기(gradient)값까지만 계산(미분).
    # 여러 층이어도 연쇄법칙으로 모든 층의 w, b 기울기가 한 번에 계산된다.

    optimizer.step()  # ? (4) 가중치 갱신이 적용

    return loss.item()  # 텐서에서 파이썬 숫자만 꺼낸다


#! keras의 model.fit(x, y, epochs=100)에 해당
for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, x, y)
    # {epoch:3d}: 정수를 3칸에 맞춤, {loss:.6f}: 소수점 아래 6자리
    print(f"epoch: {epoch:3d}/{EPOCHS}, loss: {loss:.6f}")


#! 4. 평가, 예측  ---------------------------------------------------------
def evaluate(model, criterion, x, y):
    model.eval()  # ? 평가 모드. Dropout, BatchNorm의 동작이 평가용으로 바뀐다
    with torch.no_grad():  # 기울기 기록 끔 (backward 안 함)
        y_predict = model(x)
        loss = criterion(y_predict, y)  # (예측, 정답) 순서

    return loss.item()


last_loss = evaluate(model, criterion, x, y)
print(f"최종 loss: {last_loss:.6f}")

# 새 값도 훈련 데이터의 평균, 표준편차로 변환해서 넣는다.
x_test = (torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_test)
print("[10, 1.3, 0]의 예측값: ", result.item())  # 정답 10
