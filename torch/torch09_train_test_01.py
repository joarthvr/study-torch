"""
torch09_train_test_01. 훈련 / 테스트 데이터 나누기 (방법 1: sklearn train_test_split)

[세 가지 방법 비교]
  01 sklearn train_test_split   numpy를 한 줄로 나눈다. 가장 간단하다.
  02 torch randperm             sklearn 없이 인덱스를 섞어서 나눈다.
  03 torch random_split         Dataset을 나눈다. DataLoader와 함께 쓸 때 편하다.

[학습 목표]
- 데이터를 훈련용과 평가용으로 나눈다.
- 훈련은 train으로, 평가는 test로 한다.
- 표준화는 나눈 뒤에 train 기준으로 한다.

[핵심 정리]
1. 왜 나누는가
     훈련에 쓴 데이터로 평가하면 "외운 것"을 확인할 뿐이다.
     처음 보는 데이터(test)로 평가해야 진짜 성능을 알 수 있다.
2. 순서:  나누기 -> 스케일링 -> 훈련(train) -> 평가(test)
     평균, 표준편차는 x_train에서만 구하고, x_test에도 그 값을 그대로 쓴다.
     전체 데이터로 구하면 test 정보가 훈련에 섞인다. (데이터 누수)
3. train_test_split(x, y, test_size=0.2, random_state=42)
     test_size: test 비율 (0.2 = 20%)
     random_state: 시드. 같은 값이면 매번 같게 나뉜다.
     기본으로 섞어서(shuffle) 나눈다. 순서대로 앞 80%, 뒤 20%가 아니다.
4. 반환 순서: x_train, x_test, y_train, y_test  (x, y 순서가 아니다)
5. 특성이 1개라서 (N,) -> unsqueeze(1) -> (N, 1)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
EPOCHS = 170

#! 1. Data --------------------------------------------------------

x = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

# [참고] 직접 나누기: 순서대로 앞 7개, 뒤 3개
#   x_train = x[:7]    y_train = y[:7]
#   x_test = x[7:]     y_test = y[7:]
# train_test_split은 섞어서 나누므로 test에 훈련 범위 안의 값도 들어간다.

#! ==================================================================
#! ★ [핵심] 방법 1: sklearn train_test_split
#! 한 줄로 x, y를 함께 섞어서 나눈다. 반환 순서: x_train, x_test, y_train, y_test
#! ==================================================================
# numpy 상태에서 나눈다.
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
print("train: ", x_train.tolist(), " test: ", x_test.tolist())
# ? train:  [6, 1, 8, 3, 10, 5, 4, 7]  test:  [9, 2]  (random_state가 같으면 항상 같다)
#! ==================================================================
#! ★ [핵심] 방법 1: sklearn train_test_split  — 여기까지
#! ==================================================================

# 텐서로 바꾼다. (N,) -> (N, 1)
x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)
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
