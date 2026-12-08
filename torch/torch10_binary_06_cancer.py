"""
torch10_binary_06. 이진 분류: 유방암 데이터 (breast cancer)

[학습 목표]
- 정답이 0 / 1인 이진 분류 모델을 만든다.
- Sigmoid + BCELoss, 정확도(accuracy)를 이해한다.

[핵심 정리]
1. 데이터: x (569, 30), y (569,)  0 = 악성, 1 = 양성
2. 회귀와 달라지는 점
     마지막 층   nn.Linear(?, 1) 뒤에 nn.Sigmoid()  -> 출력이 0 ~ 1 (1일 확률)
     손실 함수   nn.BCELoss()  (Binary Cross Entropy)
                 BCE = -평균( y*log(h) + (1-y)*log(1-h) )
     평가 지표   accuracy = 맞힌 개수 / 전체 개수.  np.round로 0.5 기준 0 / 1 변환
3. nn.ReLU(): 음수는 0, 양수는 그대로. 층 사이에 넣어야 깊게 쌓는 의미가 생긴다.
4. stratify=y: train과 test의 0 / 1 비율을 원본과 같게 나눈다.
5. y도 (N,) -> unsqueeze(1) -> (N, 1). 출력 모양과 같아야 BCELoss를 쓸 수 있다.

[실행 결과] (시드 42, lr=0.01)
     epoch  100   test loss 0.666   acc 0.6257   <- 171개 전부 1로 예측했다 (107/171)
     epoch 1000   test loss 0.337   acc 0.9415   <- 1로 예측 113개 (실제 107개)
     100 epoch는 훈련이 덜 된 상태다. 정확도만 보지 말고 loss와 예측 분포를 확인한다.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
torch.manual_seed(42)  # 가중치 초기값 고정 -> 실행할 때마다 같은 결과

#! 1. Data --------------------------------------------------------

datasets = load_breast_cancer()
x = datasets.data  # (569, 30)
y = datasets.target  # (569,)  0 또는 1

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.3,  # 기본값 0.25
    shuffle=True,  # 기본값 True
    random_state=42,
    stratify=y,  # ? 0 / 1 비율을 유지하면서 나눈다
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
#! ==================================================================
#! ★ [핵심] 이진 분류 모델: 마지막에 Sigmoid  — 여기부터
#! ==================================================================
model = nn.Sequential(
    nn.Linear(30, 25),  # 입력 특성 30
    nn.ReLU(),
    nn.Linear(25, 20),
    nn.ReLU(),
    nn.Linear(20, 15),
    nn.ReLU(),
    nn.Linear(15, 10),
    nn.ReLU(),
    nn.Linear(10, 1),
    nn.Sigmoid(),  # ? 출력을 0 ~ 1로 바꾼다
).to(DEVICE)
#! ==================================================================
#! ★ [핵심] 이진 분류 모델: 마지막에 Sigmoid  — 여기까지
#! ==================================================================

#! 3. 컴파일 훈련 ---------------------------------------------------------
#! ==================================================================
#! ★ [핵심] 이진 분류 손실 함수: BCELoss  — 여기부터
#! ==================================================================
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
#! ==================================================================
#! ★ [핵심] 이진 분류 손실 함수: BCELoss  — 여기까지
#! ==================================================================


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

acc = accuracy_score(y_true, np.round(y_pred))  # 0.5 기준으로 0 / 1
print(f"acc: {acc:.4f}")
