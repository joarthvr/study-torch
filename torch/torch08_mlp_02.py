"""
torch08_mlp_02. 다중 입력(특성 3개) + 다중 출력(2개)

[학습 목표]
- 출력이 2개인 데이터를 다룬다. y도 (데이터 수, 출력 수) 모양이다.
- 마지막 층의 출력 수를 y의 특성 수에 맞춘다.

[핵심 정리]
1. 데이터 모양
     x: (10, 3) 입력 특성 3개      y: (10, 2) 출력 2개
     np.array([...]).T 로 특성별로 적은 것을 (데이터 수, 특성 수)로 뒤집는다. (torch08_01 참고)
2. 마지막 층 nn.Linear(?, 2): 출력 수는 y의 특성 수(2)와 같아야 한다.
     torch08_01은 y가 1개라서 Linear(2, 1)이었다.
         3 -> 5 -> 4 -> 3 -> 2 -> 2
3. MSELoss는 (10, 2) 전체의 오차 제곱을 평균낸다. 출력별로 따로 계산하지 않는다.
4. x는 range로 만든 3개 특성이 모두 "i + 상수" 꼴이라서 표준화하면 세 열이 똑같아진다.
     (평균을 빼고 표준편차로 나누면 상수 차이가 사라진다.)
5. 예측할 값 [10, 31, 211]은 훈련 범위(0~9) 밖이다.
     Linear만 쌓은 모델은 직선이라서 범위 밖도 예측할 수 있다. (정답 [11, 0])
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
EPOCHS = 170

#! 1. Data --------------------------------------------------------
# 특성별로 적었다. shape (3, 10) -> .T -> (10, 3)
x = np.array([range(10), range(21, 31), range(201, 211)]).T
# y1 = 1 ~ 10 (증가), y2 = 10 ~ 1 (감소). shape (2, 10) -> .T -> (10, 2)
y = np.array([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [10, 9, 8, 7, 6, 5, 4, 3, 2, 1]]).T

# numpy -> 텐서. 이미 (데이터 수, 특성 수)라서 unsqueeze는 필요 없다.
x = torch.FloatTensor(x).to(DEVICE)
y = torch.FloatTensor(y).to(DEVICE)
print(x.shape, y.shape)  # torch.Size([10, 3]) torch.Size([10, 2])

# 예측할 값: [[10, 31, 211]]  (정답은 [11, 0])
#! --------------- standard scaler ----------------------------
# 예측할 때 다시 써야 하므로 평균과 표준편차를 변수로 남겨 둔다.
x_mean = torch.mean(x, dim=0)  # (3,) 특성별 평균 [4.5, 25.5, 205.5]
# torch.std는 n-1로 나눈다(표본 표준편차). sklearn StandardScaler는 n으로 나눈다.
x_std = torch.std(x, dim=0)  # (3,) 특성별 표준편차 [3.03, 3.03, 3.03]
x = (x - x_mean) / x_std  # 특성별로 평균 0, 표준편차 1
print("scaled x 평균: ", x.mean(dim=0).tolist())  # 거의 0
print("scaled x 표준편차: ", x.std(dim=0).tolist())  # 1

#! 2. 모델 구성 ---------------------------------------------------------

# keras: Dense(5, input_dim=3) -> Dense(4) -> ... -> Dense(2)
model = nn.Sequential(
    nn.Linear(3, 5),  # 입력 특성 3 -> 출력 5
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 2),  # 마지막은 y의 특성 수(2)
).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
optimizer = optim.SGD(model.parameters(), lr=0.02)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    optimizer.zero_grad()

    # (1) 순전파: 모든 층을 차례로 통과한 최종 예측값, shape (10, 2)
    hypothesis = model(x)

    loss = criterion(hypothesis, y)  # ? (2) loss = mse() 시그마(y-hypothesis) ^ 2 /n
    # n = 데이터 10개 x 출력 2개 = 20개의 평균

    loss.backward()  # ? (3) 기울기(gradient)값까지만 계산(미분).
    # 여러 층이어도 연쇄법칙으로 모든 층의 w, b 기울기가 한 번에 계산된다.

    optimizer.step()  # ? (4) 가중치 갱신이 적용

    return loss.item()  # 텐서에서 파이썬 숫자만 꺼낸다


#! keras의 model.fit(x, y, epochs=100)에 해당
for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, x, y)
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
x_test = (torch.Tensor([[10, 31, 211]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_test)  # shape (1, 2)
print("[10, 31, 211]의 예측값: ", result.tolist())  # 정답 [11, 0]
