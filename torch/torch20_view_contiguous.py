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


#! 0-1. view vs reshape ------------------------------------------
#! ==================================================================
#! ★ [핵심] view는 메모리가 한 줄로 이어져(contiguous) 있어야 된다
#! ==================================================================
# 텐서는 메모리에 한 줄로 저장된다. shape, stride는 "어떻게 읽을지" 정보일 뿐
t = torch.arange(6).reshape(2, 3)  # 메모리: 0 1 2 3 4 5
print(t, t.stride(), t.is_contiguous())  # stride (3, 1): 행 +1 -> 3칸, 열 +1 -> 1칸
# tensor([[0, 1, 2],
#         [3, 4, 5]]) (3, 1) True

# (1) view: 메모리는 그대로 두고 읽는 방법(shape)만 바꾼다 -> 복사 X, 원본과 공유
v = t.view(3, 2)
print(v.data_ptr() == t.data_ptr())  # ? True. 같은 메모리

# (2) 전치(.T, transpose, permute)는 메모리를 옮기지 않고 stride만 바꾼다
tt = t.T  # (3, 2)
print(tt.stride(), tt.is_contiguous())  # ? (1, 3) False. 순서대로 읽으면 0 3 1 4 2 5
# tt.view(6)  # ? 에러: view size is not compatible ... Use .reshape(...) instead.
# ? 왜 안 되나?
#   tt를 한 줄로 펴면 0 3 1 4 2 5 순서여야 한다.
#   그런데 메모리는 0 1 2 3 4 5 순서 그대로다.
#   view는 메모리를 옮기지 않고 "일정한 간격(stride) 하나"로 읽는 방법만 바꾼다.
#   0 -> 3 -> 1 -> 4 -> 2 -> 5 는 +3, -2, +3, -2 ... 로 간격이 일정하지 않다.
#   -> 간격 하나로는 이 순서를 표현할 수 없어서 에러. 순서대로 복사해야만 된다.

# (3) 해결 방법 두 가지
print(tt.contiguous().view(6))  # contiguous(): 순서대로 새로 복사한 뒤 view
print(tt.reshape(6))  # reshape: 되면 view, 안 되면 알아서 복사
# tensor([0, 3, 1, 4, 2, 5]) 둘 다 같다

# 정리
#   view                메모리 공유만. contiguous가 아니면 에러
#   reshape             view가 되면 view, 안 되면 복사 (항상 동작)
#   contiguous().view   reshape와 같은 결과. "복사가 일어난다"가 코드에 드러난다
#! ==================================================================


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
#! ★ [핵심] RNN 입력은 3차원 (batch, timesteps, feature)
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
#! ★ [핵심] RNN -> 모든 시점을 펴서(view) -> Linear로 숫자 1개 예측
#! ==================================================================
class RNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.rnn_layer1 = nn.RNN(
            input_size=1,  # ? feature: 한 시점에 숫자 1개
            hidden_size=32,  # ? RNN이 기억하는 값의 개수 (출력 크기)
            batch_first=True,  # ? 입력 순서 (batch, timesteps, feature)
            # False : (timesteps, batch, input_dim)
        )
        # ? 층마다 이름을 다르게. 같은 이름(fc1)에 다시 넣으면 앞의 층이 덮어써진다
        self.fc1 = nn.Linear(TIMESTEPS * 32, 16)  # ? 입력 96 = 시점 3개 x hidden 32
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)  # 출력층: 숫자 1개 (회귀)
        self.relu = nn.ReLU()  # forward에서 쓰려면 여기서 만들어 둔다

    def forward(self, x):  # x: (batch, 3, 1)
        x, _ = self.rnn_layer1(x)  # ? (batch, 3, 32). 모든 시점의 출력, 마지막 hidden
        # ? batch_first=True의 출력은 contiguous가 아니다
        #   print(x.is_contiguous(), x.stride())  # False (32, 64, 1)
        # x = x.view(x.shape[0], -1)  # ? 에러: view size is not compatible ...
        # ? 왜 안 되나? (batch 2개일 때)
        #   RNN은 내부에서 (시점, batch, hidden) 순서로 계산해서 메모리에 이렇게 놓인다.
        #     [t0 b0][t0 b1][t1 b0][t1 b1][t2 b0][t2 b1]   (칸마다 hidden 32개)
        #   batch_first=True는 메모리를 옮기지 않고 stride만 바꿔서 (batch, 시점, hidden)로 보여 준다.
        #     stride (32, 64, 1): batch +1 -> 32칸, 시점 +1 -> 64칸, hidden +1 -> 1칸
        #   샘플 b0의 96개 = [t0 b0] [t1 b0] [t2 b0] -> 사이사이에 b1이 끼어 있다.
        #   view로 (3, 32) -> 96을 합치려면 시점 stride가 32(= hidden 32 x 1)여야 하는데 64다.
        #   -> 떨어져 있는 값을 한 줄로 붙이려면 복사가 필요하다. view는 복사를 안 해서 에러.
        x = x.contiguous().view(x.shape[0], -1)  # ? (batch, 3, 32) -> (batch, 96)
        # x = x.reshape(x.shape[0], -1)  # 같은 결과
        # x = x[:, -1, :]  # (19_01) 마지막 시점만 쓰는 방법 -> fc1 입력 32
        x = self.relu(self.fc1(x))  # (batch, 16)
        x = self.relu(self.fc2(x))  # (batch, 8)
        x = self.fc3(x)  # (batch, 1). 출력층은 활성화 없음
        return x


#! ==================================================================
model = RNN().to(DEVICE)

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
