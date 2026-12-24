"""
torch24. 넷플릭스 주가 예측: 커스텀 데이터셋(시계열 자르기) + LSTM

[학습 목표]
- CSV(표 데이터)를 커스텀 Dataset으로 읽어서 시계열 윈도우로 자른다.
- 30일치 (시가, 고가, 저가)로 31일째 종가(Close)를 맞히는 LSTM 회귀를 만든다.

[핵심 정리]
1. 데이터: Kaggle 넷플릭스 주가 train.csv
     열: Date, Open, High, Low, Volume, Close
     x = iloc[:, 1:4] -> Open, High, Low (3개)     y = Close
2. 커스텀 Dataset에서 시계열 자르기 (torch19는 수기로 잘랐다)
     __getitem__(idx)
       x = self.x[idx : idx + 30]     (30, 3)  30일치
       y = self.y[idx + 30]           31일째 종가 1개
     __len__ = 전체 - 30   (마지막 30일은 다음 날 정답이 없다)
     -> 미리 다 잘라 두지 않고, 꺼낼 때 잘라서 메모리를 아낀다.
3. LSTM 입력 (batch, timesteps, feature) = (batch, 30, 3)
     feature가 3개라서 nn.LSTM(input_size=3)  (torch21은 숫자 1개라서 1)
     30일은 RNN에게 길다. 앞쪽 정보가 뒤로 갈수록 흐려진다 (기울기 소실)
     LSTM은 cell state(장기 기억)로 긴 시계열을 더 잘 기억한다.
     출력: x, (h, c) = lstm(x)   RNN과 달리 hidden이 h, c 두 개다
4. 시계열은 섞어서 나누면 안 된다 (random_split X)
     미래 데이터로 과거를 맞히는 셈이 된다. 앞 80%는 train, 뒤 20%는 test로 순서대로 나눈다.
     Subset(dataset, 인덱스): 원하는 인덱스만 골라 쓰는 Dataset
     train_loader의 shuffle=True는 괜찮다. 윈도우 안의 순서는 그대로이기 때문이다.
5. 평가 지표: RMSE = sqrt(MSE). 종가와 같은 단위(달러)라서 읽기 쉽다.
6. [주의] min-max의 최소, 최대를 전체 데이터에서 구했다. (수업 코드와 같게)
     엄밀하게는 train 부분에서만 구해야 test 정보가 섞이지 않는다.

[실행 결과]
     데이터 파일이 아직 없어서 실제 결과는 넣지 못했다. 파일을 넣고 실행한 뒤 적는다.
"""

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset

#! 0. 설정 --------------------------------------------------------
# 바꿔 가며 실험할 값은 위로 모은다. 아래 코드는 고치지 않는다.
SEED = 333
BATCH_SIZE = 32  # 한 번에 넣는 데이터 수
EPOCHS = 200
LR = 1e-3  # 0.001. 학습률
TIMESTEPS = 30  # 며칠치를 보고 다음 날을 맞힐지
HIDDEN_SIZE = 64  # LSTM이 기억하는 값의 개수
TRAIN_RATIO = 0.8  # 앞 80%는 train, 뒤 20%는 test

############################ 랜덤고정 ############################
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##################################################################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device:", DEVICE)

#! 1. 데이터 -----------------------------------------------------
# Kaggle 넷플릭스 주가 train.csv를 이 위치에 넣는다. (_data는 git에 안 올라간다)
path = Path(__file__).parent / "_data" / "kaggle" / "netflix" / "train.csv"
train_csv = pd.read_csv(path)
print(train_csv.shape)  # (행 수, 6)
print(train_csv.head())  # Date, Open, High, Low, Volume, Close


#! ==================================================================
#! ★ [핵심] 커스텀 데이터셋: 꺼낼 때 30일씩 잘라서 (x, y) 한 쌍으로
#! ==================================================================
class CustomDataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.train_csv = df

        # ? Open, High, Low 3개 열 -> (N, 3) float32
        self.x = self.train_csv.iloc[:, 1:4].to_numpy(np.float32)
        # ? 열마다 min-max 정규화 (0 ~ 1). axis=0: 열 방향으로 최소, 최대
        self.x = (self.x - np.min(self.x, axis=0)) / (
            np.max(self.x, axis=0) - np.min(self.x, axis=0)
        )
        self.y = self.train_csv["Close"].to_numpy(np.float32)  # (N,) 종가
        self.timesteps = timesteps

    # def __len__self(self):  # 오타: 이름이 __len__이 아니면 DataLoader가 못 쓴다
    def __len__(self):  # ? 마지막 30일은 다음 날 정답이 없어서 뺀다
        return len(self.x) - self.timesteps

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.timesteps]  # ? (30, 3). idx일부터 30일치
        # y = self.y[idx : self.timesteps]  # 잘못: 구간이 idx마다 줄어들다 비게 된다
        y = self.y[idx + self.timesteps]  # ? 31일째 종가 1개
        # ? return이 없으면 None이 나온다. 텐서로 바꿔서 돌려준다
        return torch.tensor(x), torch.tensor([y])  # (30, 3), (1,)


#! ==================================================================

custom_dataset = CustomDataset(train_csv, timesteps=TIMESTEPS)
print("윈도우 수:", len(custom_dataset))  # 행 수 - 30
x0, y0 = custom_dataset[0]
print("0번 샘플:", x0.shape, y0.shape)  # torch.Size([30, 3]) torch.Size([1])

# ? 시계열은 순서대로 나눈다. 앞 80% train, 뒤 20% test (섞어서 나누면 안 된다)
n_train = int(len(custom_dataset) * TRAIN_RATIO)
train_dset = Subset(custom_dataset, range(n_train))
test_dset = Subset(custom_dataset, range(n_train, len(custom_dataset)))
print("train / test:", len(train_dset), len(test_dset))

train_loader = DataLoader(train_dset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dset, batch_size=BATCH_SIZE, shuffle=False)

# 첫 배치만 꺼내서 모양 확인 (작성하던 배치 출력)
for batch_idx, (xb, yb) in enumerate(train_loader):
    print("=== 배치 ===: ", batch_idx, " =====")
    print("x:", xb.shape, " y:", yb.shape)  # (32, 30, 3)  (32, 1)
    break


#! 2. 모델 -------------------------------------------------------
#! ==================================================================
#! ★ [핵심] LSTM(feature 3개) -> 마지막 시점 -> Linear로 종가 1개
#! ==================================================================
class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()

        self.LSTM_layer1 = nn.LSTM(
            input_size=input_size,  # ? 3: Open, High, Low
            hidden_size=hidden_size,
            batch_first=True,  # (batch, timesteps, feature)
        )
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 1)  # 출력층: 종가 1개 (회귀)
        self.relu = nn.ReLU()

    def forward(self, x):  # x: (batch, 30, 3)
        x, _ = self.LSTM_layer1(x)  # ? (batch, 30, 64). _ = (h, c)는 안 쓴다
        x = x[:, -1, :]  # ? (batch, 64). 마지막 날의 출력만 쓴다
        x = self.relu(self.fc1(x))  # (batch, 32)
        x = self.fc2(x)  # (batch, 1). 출력층은 활성화 없음
        return x


#! ==================================================================
model = LSTM(input_size=3, hidden_size=HIDDEN_SIZE).to(DEVICE)
print(model)

#! 3. 컴파일, 훈련 -------------------------------------------------
criterion = nn.MSELoss()  # 회귀
optimizer = optim.Adam(model.parameters(), lr=LR)


def train(model, criterion, optimizer, loader):
    model.train()
    total_loss, total = 0.0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()
        hypothesis = model(x_batch)  # (batch, 1)
        loss = criterion(hypothesis, y_batch)  # ? (batch, 1)끼리 비교
        loss.backward()
        optimizer.step()

        # ? 마지막 배치가 작아서 배치 크기를 곱해서 합친다
        total_loss += loss.item() * len(y_batch)
        total += len(y_batch)

    return total_loss / total  # 평균 MSE


@torch.no_grad()
def evaluate(model, criterion, loader):
    model.eval()
    total_loss, total = 0.0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        loss = criterion(model(x_batch), y_batch)
        total_loss += loss.item() * len(y_batch)
        total += len(y_batch)

    return total_loss / total


print(f"훈련 시작: epoch {EPOCHS}번, epoch마다 {len(train_loader)}번 갱신")
for epoch in range(1, EPOCHS + 1):
    start = time.time()
    train_loss = train(model, criterion, optimizer, train_loader)
    if epoch % 20 == 0:  # 200번 다 찍으면 너무 길다
        print(
            f"epoch: {epoch:3d}/{EPOCHS}, loss(MSE): {train_loss:.2f}, "
            f"RMSE: {train_loss**0.5:.2f}, {time.time() - start:.2f}초"
        )

#! 4. 평가, 예측 -------------------------------------------------
# ? test(뒤 20%)는 여기서 딱 한 번만 쓴다
test_mse = evaluate(model, criterion, test_loader)
print("======================")
print(f"최종 test RMSE: {test_mse**0.5:.2f}")  # ? 평균적으로 몇 달러 틀리는지

# test 앞쪽 5일: 실제 종가와 예측 비교
x_test, y_test = next(iter(test_loader))
model.eval()
with torch.no_grad():
    y_pred = model(x_test.to(DEVICE)).cpu()
for real, pred in zip(y_test[:5].flatten().tolist(), y_pred[:5].flatten().tolist()):
    print(f"실제: {real:8.2f}   예측: {pred:8.2f}")
