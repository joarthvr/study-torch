import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchinfo import summary

#! 0. 설정 --------------------------------------------------------
SEED = 333
BATCH_SIZE = 2  # 데이터가 7개뿐이라 작게
TIMESTEPS = 3  # 앞의 몇 개를 보고 다음 값을 맞힐지
EPOCHS = 1000  # 데이터가 7개뿐이라 많이 돌린다
LR = 1e-3  # 0.001. 학습률

############################ 랜덤고정 ############################
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##################################################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device:", DEVICE)


#! 1. 데이터 ------------------------------------------------------
datasets = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# ? 앞 3개 -> 다음 1개. 수기로 나눴다. [8, 9, 10]은 정답이 없어서 뺀다
x = np.array(
    [
        [1, 2, 3],
        [2, 3, 4],
        [3, 4, 5],
        [4, 5, 6],
        [5, 6, 7],
        [6, 7, 8],
        [7, 8, 9],
    ]
)
y = np.array([4, 5, 6, 7, 8, 9, 10])
print(x.shape, y.shape)  # (7, 3) (7,)

#! ==================================================================
#! ★ [핵심] LSTM 입력은 3차원 (batch, timesteps, feature)
#! ==================================================================
x = x.reshape(x.shape[0], x.shape[1], 1)  # ? (7, 3) -> (7, 3, 1)
y = y.reshape(-1, 1)  # ? (7,) -> (7, 1). 모델 출력 (batch, 1)과 맞춘다
print(x.shape, y.shape)  # (7, 3, 1) (7, 1)
#! ==================================================================

# ? (1) 토치 텐서로 바꾼다. 정수 -> float32 (회귀라서)
x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).to(DEVICE)

# ? (2) x, y를 한 쌍으로 묶는다. train_set[0] -> (x[0], y[0])
train_set = TensorDataset(x, y)

# ? (3) 배치로 나눈다. 7개 / 2 -> 2, 2, 2, 1 (4번)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
print("배치 수:", len(train_loader))  # 4

# 첫 배치만 꺼내서 모양 확인
x_batch, y_batch = next(iter(train_loader))
print("첫 배치 x:", x_batch.shape, " y:", y_batch.shape)
# torch.Size([2, 3, 1])  torch.Size([2, 1])


#! 2. 모델 -------------------------------------------------------
#! ==================================================================
#! ★ [핵심] LSTM -> 마지막 시점만 꺼내서 -> Linear로 숫자 1개 예측
#! ==================================================================
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.LSTM_layer1 = nn.LSTM(
            input_size=1,  # ? feature: 한 시점에 숫자 1개
            hidden_size=32,  # ? LSTM이 기억하는 값의 개수 (출력 크기)
            batch_first=True,  # ? 입력 순서 (batch, timesteps, feature)
            # False : (timesteps, batch, input_dim)
        )
        # ? 층마다 이름을 다르게. 같은 이름(fc1)에 다시 넣으면 앞의 층이 덮어써진다
        self.fc1 = nn.Linear(32, 16)  # 입력 32 = LSTM의 hidden_size
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)  # 출력층: 숫자 1개 (회귀)
        self.relu = nn.ReLU()  # forward에서 쓰려면 여기서 만들어 둔다

    def forward(self, x):  # x: (batch, 3, 1)
        x, _ = self.LSTM_layer1(x)  # ? (batch, 3, 32). 모든 시점의 출력, 마지막 hidden
        # x = x.reshape(-1, 3 * 32)  # 모든 시점을 다 쓰는 방법 -> fc1 입력 96
        x = x[:, -1, :]  # ? (batch, 32). 마지막 시점만 쓴다
        x = self.relu(self.fc1(x))  # (batch, 16)
        x = self.relu(self.fc2(x))  # (batch, 8)
        x = self.fc3(x)  # (batch, 1). 출력층은 활성화 없음
        return x


#! ==================================================================
model = LSTM().to(DEVICE)

summary(model, (BATCH_SIZE, TIMESTEPS, 1))  # (batch, timesteps, feature)


#! 3. 컴파일, 훈련 -------------------------------------------------
criterion = nn.MSELoss()  # 회귀: (예측 - 정답)^2 의 평균
optimizer = optim.Adam(model.parameters(), lr=LR)


def train(model, criterion, optimizer, loader):
    model.train()  # 훈련 모드
    total_loss, total = 0.0, 0

    for x_batch, y_batch in loader:  # x: (batch, 3, 1), y: (batch, 1)
        optimizer.zero_grad()
        hypothesis = model(x_batch)  # (1) 순전파: (batch, 1)
        loss = criterion(hypothesis, y_batch)  # ? (2) (batch, 1)끼리 비교
        loss.backward()  # ? (3) 기울기 계산
        optimizer.step()  # ? (4) 가중치 갱신

        # ? 마지막 배치는 1개라서 배치 크기를 곱해서 합친다
        total_loss += loss.item() * len(y_batch)
        total += len(y_batch)

    return total_loss / total  # 평균 loss


for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, train_loader)
    if epoch % 100 == 0:  # 1000번 다 찍으면 너무 길다
        print(f"epoch: {epoch:4d}/{EPOCHS}, loss: {loss:.6f}")


#! 4. 평가, 예측 -------------------------------------------------
@torch.no_grad()  # 기울기 기록 끔
def predict(model, x):
    model.eval()  # 평가 모드
    return model(x)


# ? 훈련 데이터 전체 예측. 정답 4 ~ 10과 비교
y_pred = predict(model, x)
print("======================")
print("정답:", y.flatten().tolist())
print("예측:", [round(v, 2) for v in y_pred.flatten().tolist()])

#! ==================================================================
#! ★ [핵심] 새 데이터도 훈련과 같은 3차원으로 바꿔서 넣는다
#! ==================================================================
x_pred = np.array([8, 9, 10])  # 훈련에 못 쓴 마지막 3개 -> 다음 값 11을 맞혀 본다
x_pred = x_pred.reshape(1, TIMESTEPS, 1)  # ? (3,) -> (1, 3, 1). batch 1개
x_pred = torch.tensor(x_pred, dtype=torch.float32).to(DEVICE)

result = predict(model, x_pred)  # (1, 1)
print(f"[8, 9, 10]의 다음 값 예측: {result.item():.4f}")  # 정답 11
#! ==================================================================
