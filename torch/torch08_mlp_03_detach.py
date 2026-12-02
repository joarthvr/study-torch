"""
torch08_mlp_03_detach. 다중 출력: 입력 특성 1개 -> 출력 3개 (방법 2: detach)

[학습 목표]
- 입력은 1개, 출력은 3개인 데이터의 shape를 맞춘다.
- 예측 결과를 NumPy로 바꾸는 방법(cpu, numpy)을 안다.

[핵심 정리]
1. 데이터 모양
     x: (10,) -> unsqueeze(1) -> (10, 1)   입력 특성 1개
     y: (10, 3)                            출력 3개
     x는 특성이 1개라서 unsqueeze(1)이 필요하다. (torch08_02는 특성이 3개라 필요 없었다.)
2. nn.Linear(1, 5)로 시작해서 마지막 Linear(2, 3)이 y의 특성 수(3)와 같다.
         1 -> 5 -> 4 -> 3 -> 2 -> 3
3. 예측할 값도 (데이터 수, 특성 수)로 넣는다. [[10]]이 맞고 [10]은 틀리다.
4. 결과를 NumPy로 바꾸는 두 가지 방법  (비교: torch08_mlp_03.py)
     [방법 1] with torch.no_grad() 안에서 예측한다.
         기울기 기록이 처음부터 없어서 detach()가 필요 없다.
             result.cpu().numpy()
     [방법 2] with 없이 예측하고 detach()로 기록을 끊는다.
             result.detach().cpu().numpy()   <- 이 파일
     공통: GPU 텐서는 .cpu()로 CPU 메모리에 가져온 뒤 .numpy()를 쓴다.
     값이 여러 개면 .item()은 안 되고 .tolist()나 .numpy()를 쓴다.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
EPOCHS = 170
torch.manual_seed(42)  # 가중치 초기값을 고정 -> with 버전과 결과가 같아진다

#! 1. Data --------------------------------------------------------

x = np.array(range(10))
# 출력 3개를 특성별로 적었다. shape (3, 10) -> .T -> (10, 3)
y = np.array(
    [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [10, 9, 8, 7, 6, 5, 4, 3, 2, 1],
        [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    ]
).T

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)  # (10,) -> (10, 1)
y = torch.FloatTensor(y).to(DEVICE)  # (10, 3)
print(x.shape, y.shape)  # torch.Size([10, 1]) torch.Size([10, 3])


#! --------------- standard scaler ----------------------------

x_mean = torch.mean(x, dim=0)  # (1,) 특성이 1개라서 값도 1개 [4.5]
x_std = torch.std(x, dim=0)  # (1,) [3.03]

x = (x - x_mean) / x_std


#! 2. 모델 구성 ---------------------------------------------------------
model = nn.Sequential(
    nn.Linear(1, 5),  # 입력 특성 1 -> 출력 5
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 3),  # 마지막은 y의 특성 수(3)
).to(DEVICE)


#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
optimizer = optim.SGD(model.parameters(), lr=0.02)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    optimizer.zero_grad()

    hypothesis = model(x)  # shape (10, 3)

    loss = criterion(hypothesis, y)  # ? (2) loss = mse() 시그마(y-hypothesis) ^ 2 /n

    loss.backward()  # ? (3) 기울기(gradient)값까지만 계산(미분).

    optimizer.step()  # ? (4) 가중치 갱신이 적용

    return loss.item()


for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, x, y)
    print(f"epoch: {epoch:3d}/{EPOCHS}, loss: {loss:.6f}")


#! 4. 평가, 예측  ---------------------------------------------------------
def evaluate(model, criterion, x, y):
    model.eval()  # ? 평가 모드. Dropout, BatchNorm의 동작이 평가용으로 바뀐다
    with torch.no_grad():
        y_predict = model(x)
        loss = criterion(y_predict, y)
    return loss.item()


last_loss = evaluate(model, criterion, x, y)
print(f"최종 loss: {last_loss:.6f}")

x_test = (torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std

#! [방법 2] with 없이 예측 -> 기울기 기록이 붙는다
result = model(x_test)  # shape (1, 3)
print("[10]의 예측값: ", result.tolist())  # 정답 [11, 0, -1]
print("requires_grad: ", result.requires_grad)  # True
print("grad_fn: ", result.grad_fn)  # <AddmmBackward0 ...>

# detach() 없이 변환하면 에러
try:
    result.cpu().numpy()
except RuntimeError as e:
    print("detach 없이: ", e)

# detach()로 기록을 끊고 -> CPU로 -> NumPy로
print("numpy: ", result.detach().cpu().numpy())
