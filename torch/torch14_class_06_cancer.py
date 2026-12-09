"""
torch14_class_06. 클래스 모델 연습: 유방암 (이진 분류)

[연습 방법]
- "직접 작성" 부분의 TODO만 채운다. 나머지는 완성돼 있다.
- 채우기 전에 실행하면 에러가 난다. (파라미터가 없는 모델이라서)
- 층을 위 구조의 순서대로 정의하면 시드가 같아서 아래 [목표 결과]와 같게 나온다.

[목표 결과]
     test loss: 0.666287   acc: 0.6257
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

# return_X_y=True: (x, y)를 바로 받는다
x, y = load_breast_cancer(return_X_y=True)
# x: (569, 30)   y: (569,)  0 또는 1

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
#! ★ [직접 작성] 클래스로 모델 만들기
#! 만들 구조: 30 -> 25 -> 20 -> 15 -> 10 -> 1 -> Sigmoid  (층 사이마다 ReLU)
#! ==================================================================
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        # TODO 1. 부모 클래스 초기화
        # TODO 2. 층과 활성화 함수 정의 (위 구조 순서대로)
        pass

    def forward(self, x):
        # TODO 3. 정의한 층을 순서대로 연결하고 결과를 return
        pass


#! ==================================================================
#! ★ [직접 작성] 클래스로 모델 만들기
#! ==================================================================
model = Model(30, 1).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
#! ==================================================================
#! ★ [핵심] 이진 분류 손실 함수: BCELoss
#! ==================================================================
criterion = nn.BCELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)
#! ==================================================================
#! ★ [핵심] 이진 분류 손실 함수: BCELoss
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
