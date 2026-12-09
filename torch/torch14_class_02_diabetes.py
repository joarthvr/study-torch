"""
torch14_class_02. 클래스 모델 (완성 예시): 당뇨병 데이터 (회귀)

[핵심 정리]
1. 클래스 모델은 두 곳으로 나뉜다.
     __init__   층을 "정의"한다. 첫 줄에 super().__init__()
     forward    층을 "연결"한다. model(x)를 부르면 실행된다.
2. torch11_regression_02의 nn.Sequential(nn.Linear(10, 1))과 같은 모델이다.
     시드가 같아서 결과도 같다.
3. 데이터: x (442, 10), y (442,)  회귀라서 MSELoss, 평가는 R2

[실행 결과] (시드 42, SGD lr=0.01, 100 epoch)
     test loss 3385.935303   r2 0.3728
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

# return_X_y=True: (x, y)를 바로 받는다
x, y = load_diabetes(return_X_y=True)
# x: (442, 10)   y: (442,)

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
#! ==================================================================
#! ★ [핵심] 클래스로 모델 만들기: __init__ + forward
#! ==================================================================
class Model(nn.Module):  # nn.Module을 상속받는다
    def __init__(self, input_dim, output_dim):  # 층을 "정의"하는 곳
        super().__init__()  # 부모(nn.Module) 초기화. 빠뜨리면 에러
        self.linear1 = nn.Linear(input_dim, output_dim)

    def forward(self, x):  # 층을 "연결"하는 곳
        x = self.linear1(x)  # 회귀: 마지막에 활성화 함수 없음
        return x


model = Model(10, 1).to(DEVICE)  # 입력 특성 10, 출력 1
#! ==================================================================
#! ★ [핵심] 클래스로 모델 만들기: __init__ + forward
#! ==================================================================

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
#! ★ [핵심] 회귀 평가 지표: R2
#! ==================================================================
r2 = r2_score(y_true, y_pred)  # (정답, 예측) 순서. 바꾸면 값이 달라진다
print(f"r2: {r2:.4f}")
#! ==================================================================
#! ★ [핵심] 회귀 평가 지표: R2
#! ==================================================================
