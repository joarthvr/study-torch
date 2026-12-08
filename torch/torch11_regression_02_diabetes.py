"""
torch11_regression_02. 회귀: 당뇨병 데이터 (diabetes)

[학습 목표]
- 층 하나짜리(Linear) 모델로 회귀하고 R2로 평가한다.

[핵심 정리]
1. 데이터: x (442, 10), y (442,)  y는 1년 뒤 병의 진행 정도 (25 ~ 346)
2. nn.Linear(10, 1) 하나 = 다중 선형 회귀  h = w1*x1 + ... + w10*x10 + b
3. y가 커서 MSE loss도 수천 단위로 나온다. 크기만 보지 말고 R2를 본다.
     R2 = 1 - (오차 제곱의 합) / (정답과 정답 평균의 차이 제곱의 합)
     1이면 완벽, 0이면 평균만 찍은 수준, 음수면 평균보다 못하다.

[실행 결과] (시드 42, lr=0.01)
     epoch  100   test loss 3386   r2 0.3728
     epoch 1000   test loss 2830   r2 0.4758
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_diabetes
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
torch.manual_seed(42)  # 가중치 초기값 고정 -> 실행할 때마다 같은 결과

#! 1. Data --------------------------------------------------------

datasets = load_diabetes()
x = datasets.data  # (442, 10)
y = datasets.target  # (442,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42
)

#! --------------- standard scaler ----------------------------
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)  # train에서 평균, 표준편차를 구하고 변환
x_test = scaler.transform(x_test)  # test는 train의 값으로 변환만 한다

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)


#! 2. 모델 구성 ---------------------------------------------------------
model = nn.Sequential(
    nn.Linear(10, 1),  # 입력 특성 10 -> 출력 1
).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    optimizer.zero_grad()

    hypothesis = model(x)  # (1) 순전파

    loss = criterion(hypothesis, y)  # ? (2) 손실 계산

    loss.backward()  # ? (3) 기울기(gradient) 계산

    optimizer.step()  # ? (4) 가중치 갱신

    return loss.item()


EPOCHS = 100
for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print(f"epoch: {epoch:3d}/{EPOCHS}, loss: {loss:.6f}")


#! 4. 평가, 예측  ---------------------------------------------------------
def evaluate(model, criterion, x, y):
    model.eval()  # ? 평가 모드
    with torch.no_grad():
        y_predict = model(x)
        loss = criterion(y_predict, y)  # (예측, 정답) 순서
    return loss.item()


last_loss = evaluate(model, criterion, x_test, y_test)
print(f"test loss: {last_loss:.6f}")

with torch.no_grad():
    y_pred = model(x_test).cpu().numpy()  # sklearn 지표는 numpy(CPU)를 받는다
y_true = y_test.cpu().numpy()

#! ==================================================================
#! ★ [핵심] 회귀 평가 지표: R2  — 여기부터
#! ==================================================================
r2 = r2_score(y_true, y_pred)  # (정답, 예측) 순서. 바꾸면 값이 달라진다
print(f"r2: {r2:.4f}")
#! ==================================================================
#! ★ [핵심] 회귀 평가 지표: R2  — 여기까지
#! ==================================================================
