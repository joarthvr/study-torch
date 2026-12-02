"""
torch09_train_test_03. 훈련 / 테스트 데이터 나누기 (방법 3: torch random_split)

[세 가지 방법 비교]
  01 sklearn train_test_split   numpy를 한 줄로 나눈다. 가장 간단하다.
  02 torch randperm             sklearn 없이 인덱스를 섞어서 나눈다.
  03 torch random_split         Dataset을 나눈다. DataLoader와 함께 쓸 때 편하다.
  (같은 시드 42여도 섞는 방식이 달라서 서로 다르게 나뉜다. 나머지 코드는 모두 같다.)

[핵심 정리]
1. random_split(dataset, [0.8, 0.2]): Dataset을 비율대로 나눈다.
     TensorDataset(x, y)로 x와 y를 한 묶음으로 만들어서 나눈다.
     (정수 [8, 2]로 개수를 직접 줘도 된다.)
2. 반환값은 텐서가 아니라 Subset이다.
     train_ds[:] 로 (x, y) 텐서를 한 번에 꺼낸다.
     DataLoader에 그대로 넘겨 배치로 나눠 쓸 수도 있다. (다음 단원)
3. x와 y가 같은 인덱스로 함께 나뉘므로 짝이 어긋날 일이 없다.
4. 순서:  나누기 -> 스케일링 -> 훈련(train) -> 평가(test)
     평균, 표준편차는 x_train에서만 구한다. (데이터 누수 방지)
5. 특성이 1개라서 (N,) -> unsqueeze(1) -> (N, 1)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, random_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
EPOCHS = 170

#! 1. Data --------------------------------------------------------

x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# 텐서로 바꾼다. (N,) -> (N, 1)  (나누는 건 CPU에서 하고 나중에 GPU로 보낸다)
X = torch.FloatTensor(x).unsqueeze(1)
Y = torch.FloatTensor(y).unsqueeze(1)

#! ==================================================================
#! ★ [핵심] 방법 3: torch random_split  — 여기부터
#! x, y를 Dataset으로 묶어서 비율대로 나눈다. 결과는 Subset이라 [:]로 꺼낸다.
#! ==================================================================
dataset = TensorDataset(X, Y)  # x와 y를 한 묶음으로
train_ds, test_ds = random_split(
    dataset, [0.8, 0.2], generator=torch.Generator().manual_seed(42)
)
print(len(train_ds), len(test_ds))  # 8 2

x_train, y_train = (t.to(DEVICE) for t in train_ds[:])  # Subset -> (x, y) 텐서
x_test, y_test = (t.to(DEVICE) for t in test_ds[:])
#! ==================================================================
#! ★ [핵심] 방법 3: torch random_split  — 여기까지
#! ==================================================================
print("train: ", x_train.flatten().tolist(), " test: ", x_test.flatten().tolist())
print(x_train.shape, x_test.shape)  # torch.Size([8, 1]) torch.Size([2, 1])

#! --------------- standard scaler ----------------------------
# 평균과 표준편차는 "train"에서만 구한다. 예측할 때도 같은 값을 쓰려고 변수로 남긴다.
x_mean = torch.mean(x_train, dim=0)  # (1,) train 평균
# torch.std는 n-1로 나눈다(표본 표준편차). sklearn StandardScaler는 n으로 나눈다.
x_std = torch.std(x_train, dim=0)  # (1,) train 표준편차
x_train = (x_train - x_mean) / x_std  # train: 평균 0, 표준편차 1
x_test = (x_test - x_mean) / x_std  # test: train의 값으로 변환 (다시 구하지 않는다)
print("scaled x_train 평균: ", x_train.mean(dim=0).tolist())  # 거의 0
print("scaled x_train 표준편차: ", x_train.std(dim=0).tolist())  # 1


#! 2. 모델 구성 ---------------------------------------------------------
torch.manual_seed(42)  # 모델 가중치 초기값 고정 -> 분할 방법만 달라지게 비교

model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)


#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
optimizer = optim.SGD(model.parameters(), lr=0.02)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    optimizer.zero_grad()

    # (1) 순전파: 모든 층을 차례로 통과한 최종 예측값, shape (8, 1)
    hypothesis = model(x)

    loss = criterion(hypothesis, y)  # ? (2) loss = mse() 시그마(y-hypothesis) ^ 2 /n
    # n = train 데이터 8개의 평균

    loss.backward()  # ? (3) 기울기(gradient)값까지만 계산(미분).
    # 여러 층이어도 연쇄법칙으로 모든 층의 w, b 기울기가 한 번에 계산된다.

    optimizer.step()  # ? (4) 가중치 갱신이 적용

    return loss.item()  # 텐서에서 파이썬 숫자만 꺼낸다


#! keras의 model.fit(x_train, y_train, epochs=100)에 해당
for epoch in range(1, EPOCHS + 1):
    loss = train(model, criterion, optimizer, x_train, y_train)  # train으로만 훈련
    print(f"epoch: {epoch:3d}/{EPOCHS}, loss: {loss:.6f}")


#! 4. 평가, 예측  ---------------------------------------------------------
def evaluate(model, criterion, x, y):
    model.eval()  # ? 평가 모드. Dropout, BatchNorm의 동작이 평가용으로 바뀐다
    with torch.no_grad():  # 기울기 기록 끔 (backward 안 함)
        y_predict = model(x)
        loss = criterion(y_predict, y)  # (예측, 정답) 순서

    return loss.item()


# keras: model.evaluate(x_test, y_test). 훈련에 안 쓴 test로 평가한다.
train_loss = evaluate(model, criterion, x_train, y_train)
test_loss = evaluate(model, criterion, x_test, y_test)
print(f"train loss: {train_loss:.6f}")
print(f"test  loss: {test_loss:.6f}")  # train보다 크면 처음 보는 데이터에 약하다는 뜻

# 새 값도 train의 평균, 표준편차로 변환해서 넣는다. (x_test와 이름이 겹치지 않게 x_new)
x_new = (torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std
with torch.no_grad():
    result = model(x_new)  # shape (1, 1)
print("[11]의 예측값: ", result.item())  # 정답 11
