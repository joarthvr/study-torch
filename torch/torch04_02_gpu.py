import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch: ", torch.__version__, "사용 DEVICE: ", DEVICE)
# ? torch:  2.15.0+cu132 사용 DEVICE:  cuda


#! 1. Data --------------------------------------------------------

x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

#! 2. 모델 구성 ---------------------------------------------------------

model = nn.Linear(1, 1).to(DEVICE)  # torch: (입력 특성 1, 출력 특성 1)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
# optimizer = optim.Adam(model.parameters(), lr=0.01)
# model.parameters(): 갱신할 대상(w, b), lr: 한 번에 갱신하는 크기(학습률)
optimizer = optim.SGD(model.parameters(), lr=0.005)


def train(model, criterion, optimizer, x, y):
    model.train()  # 훈련 모드 (기본값)
    # 기울기는 누적되므로 매번 0으로 초기화하고 시작한다.
    optimizer.zero_grad()

    hypothesis = model(x)  # (1) 순전파: h = wx + b

    loss = criterion(hypothesis, y)  # ? (2) loss = mse() 시그마(y-hypothesis) ^ 2 /n

    loss.backward()  # ? (3) 기울기(gradient)값까지만 계산(미분).

    optimizer.step()  # ? (4) 가중치 갱신이 적용

    return loss.item()  # 텐서에서 파이썬 숫자만 꺼낸다


#! keras의 model.fit(x, y, epochs=100)에 해당
epochs = 170
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, x, y)
    # {epoch:3d}: 정수를 3칸에 맞춤, {loss:.6f}: 소수점 아래 6자리
    print(f"epoch: {epoch:3d}/{epochs}, loss: {loss:.6f}")


#! 4. 평가, 예측  ---------------------------------------------------------
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval()  # ? 평가 모드. Dropout, BatchNorm의 동작이 평가용으로 바뀐다
    # with: 블록 안에서만 적용하고, 빠져나오면 원래대로 돌아온다
    with torch.no_grad():  # 기울기 기록 끔 (backward 안 함 -> 메모리 절약, 빠름)
        y_predict = model(x)
        loss = criterion(y_predict, y)  # (예측, 정답) 순서

    return loss.item()


last_loss = evaluate(model, criterion, x, y)
print(f"최종 loss: {last_loss:.6f}")

result = model(torch.Tensor([[4]]).to(DEVICE))
print("4의 예측값: ", result)
print("4의 예측값: ", result.item())

"""
최종 loss: 0.009312
4의 예측값:  tensor([[4.1934]], grad_fn=<AddmmBackward0>)
4의 예측값:  4.19343376159668
"""
