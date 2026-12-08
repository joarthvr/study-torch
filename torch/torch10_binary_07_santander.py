"""
torch10_binary_07. 이진 분류: 캐글 Santander 고객 거래 예측

[학습 목표]
- CSV 파일을 pandas로 읽어 x, y로 나눈다.
- 불균형 데이터에서는 정확도만 보면 안 된다는 것을 안다.

[준비]
- pip install pandas
- 캐글 "Santander Customer Transaction Prediction"의 train.csv, test.csv를
  ./_data/kaggle_santander/ 에 넣는다. (실행하는 폴더 기준 경로)

[핵심 정리]
1. pd.read_csv(..., index_col=0): 첫 열(ID_code)은 특성이 아니라 인덱스로 쓴다.
2. x = train_csv.drop("target", axis=1), y = train_csv["target"]  특성 200개
3. y는 pandas Series라서 .to_numpy()로 바꾼 뒤 텐서로 만든다.
4. 불균형 데이터: target이 1인 비율이 약 10%다.
     전부 0이라고 찍어도 정확도가 약 0.90이다.
     그래서 "1이라고 예측한 개수"와 roc_auc_score도 같이 본다.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
torch.manual_seed(42)  # 가중치 초기값 고정 -> 실행할 때마다 같은 결과

#! 1. Data --------------------------------------------------------

path = "./_data/kaggle_santander/"

train_csv = pd.read_csv(path + "train.csv", index_col=0)
test_csv = pd.read_csv(path + "test.csv", index_col=0)  # 제출용 (정답 없음)

x = train_csv.drop("target", axis=1)  # 특성 200개
y = train_csv["target"]  # 0 또는 1

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42, stratify=y
)

#! --------------- standard scaler ----------------------------
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)  # train에서 평균, 표준편차를 구하고 변환
x_test = scaler.transform(x_test)  # test는 train의 값으로 변환만 한다

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train.to_numpy(), dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test.to_numpy(), dtype=torch.float32).unsqueeze(1).to(DEVICE)
print(x_train.shape, y_train.shape, x_test.shape, y_test.shape)


#! 2. 모델 구성 ---------------------------------------------------------
model = nn.Sequential(
    nn.Linear(200, 100),  # 입력 특성 200
    nn.ReLU(),
    nn.Linear(100, 50),
    nn.LeakyReLU(),  # ReLU와 달리 음수도 조금(0.01배) 통과시킨다
    nn.Linear(50, 1),
    nn.Sigmoid(),
).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.BCELoss()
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
#! ★ [핵심] 불균형 데이터: 정확도와 함께 확인  — 여기부터
#! ==================================================================
y_label = np.round(y_pred)
print(f"acc: {accuracy_score(y_true, y_label):.4f}")
print(f"전부 0으로 찍은 acc: {1 - y_true.mean():.4f}")  # 비교 기준
print("1로 예측한 개수: ", int(y_label.sum()), "/ 실제 1의 개수: ", int(y_true.sum()))
print(f"roc_auc: {roc_auc_score(y_true, y_pred):.4f}")  # 0.5면 찍기 수준
#! ==================================================================
#! ★ [핵심] 불균형 데이터: 정확도와 함께 확인  — 여기까지
#! ==================================================================
