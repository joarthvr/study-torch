"""
torch05. 표준화(StandardScaler)를 적용한 선형 회귀

[학습 목표]
- 입력 x를 평균 0, 표준편차 1로 표준화한다.
- 훈련한 모델에 새 값을 넣을 때도 같은 평균, 표준편차로 변환한다.

[핵심 정리]
1. 표준화: x' = (x - 평균) / 표준편차
     x의 단위와 크기가 달라도 같은 범위로 맞춰져 훈련이 안정적이다.
     (특성이 여러 개일 때 효과가 크다.)
2. 평균, 표준편차는 "훈련 데이터"에서 구하고, 평가, 예측에도 그 값을 그대로 쓴다.
     예측할 값에서 다시 구하면 기준이 달라져서 결과가 틀어진다.
3. 스케일링은 모델 훈련 "전에" 한다. 훈련 후에 바꾸면 모델은 원래 크기의 x로 배웠기 때문에 맞지 않는다.
4. y(정답)는 이번에는 스케일링하지 않는다. 그래서 예측값은 그대로 y의 크기로 나온다.
5. 학습률(lr)과 같이 봐야 한다. 같은 170 epoch로 비교한 결과 (4의 예측값, 정답 4)
     lr=0.005  스케일 X: 3.49   스케일 O: 3.09   <- lr이 작으면 스케일 후가 더 느리다
     lr=0.05   스케일 X: 3.92   스케일 O: 4.00   <- lr을 키우면 스케일 후가 더 정확하다
   (x가 [-1, 0, 1]로 작아져서 기울기도 작아지므로 lr을 키워도 안정적이다.)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch: ", torch.__version__, "사용 DEVICE: ", DEVICE)
# ? torch:  2.15.0+cu132 사용 DEVICE:  cuda


#! 1. Data --------------------------------------------------------

x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

#! --------------- standard scaler ----------------------------
# 예측할 때 다시 써야 하므로 평균과 표준편차를 변수로 남겨 둔다.
x_mean = torch.mean(x)  # 2.0
# torch.std는 n-1로 나눈다(표본 표준편차). sklearn StandardScaler는 n으로 나눈다.
x_std = torch.std(x)  # 1.0
x = (x - x_mean) / x_std  # [[-1], [0], [1]]
print("scaled x: ", x.flatten().tolist())

#! 2. 모델 구성 ---------------------------------------------------------

model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
# optimizer = optim.Adam(model.parameters(), lr=0.01)
# model.parameters(): 갱신할 대상(w, b), lr: 한 번에 갱신하는 크기(학습률)
optimizer = optim.SGD(model.parameters(), lr=0.005)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    # 기울기는 누적되므로 매번 0으로 초기화하고 시작한다.
    optimizer.zero_grad()

    hypothesis = model(x)  # (1) 순전파: h = wx + b

    loss = criterion(hypothesis, y)  # ? (2) loss = mse() 시그마(y-hypothesis) ^ 2 /n

    loss.backward()  # ? (3) 기울기(gradient)값까지만 계산(미분).

    optimizer.step()  # ? (4) 가중치 갱신이 적용

    return loss.item()  # 텐서에서 파이썬 숫자만 꺼낸다


#! keras의 model.fit(x, y, epochs=100)에 해당
epochs = 170
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    # {epoch:3d}: 정수를 3칸에 맞춤, {loss:.6f}: 소수점 아래 6자리
    print(f"epoch: {epoch:3d}/{epochs}, loss: {loss:.6f}")


#! 4. 평가, 예측  ---------------------------------------------------------
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()  # ? 평가 모드. Dropout, BatchNorm의 동작이 평가용으로 바뀐다
    # with: 블록 안에서만 적용하고, 빠져나오면 원래대로 돌아온다
    with torch.no_grad():  # 기울기 기록 끔 (backward 안 함 -> 메모리 절약, 빠름)
        y_predict = model(x)
        loss = criterion(y_predict, y)  # (예측, 정답) 순서

    return loss.item()


last_loss = evaluate(model, criterion, x, y)
print(f"최종 loss: {last_loss:.6f}")

# 새 값도 훈련 때와 같은 평균, 표준편차로 변환해서 넣는다. (4 -> 2.0)
x_test = (torch.Tensor([[4]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_test)
print("4의 예측값: ", result.item())
