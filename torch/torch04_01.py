"""
torch04_01. 선형 회귀: 데이터 -> 모델 -> 훈련

[학습 목표]
- NumPy 데이터를 텐서로 바꾸고 shape를 맞춘다.
- 손실 함수와 optimizer를 정하고 1번 훈련하는 함수를 만든다.
- 훈련한 모델을 평가하고 새 값을 예측한다.

[핵심 정리]
1. FloatTensor: float32 텐서를 만든다.
2. unsqueeze(1): 1번 자리에 크기 1인 차원을 추가한다. (3,) -> (3, 1)
3. nn.Linear(1, 1): torch03과 같은 y = wx + b
4. keras와 비교
     Sequential + Dense        ->  nn.Linear
     compile(loss, optimizer)  ->  criterion, optimizer를 각각 만든다
     fit()                     ->  훈련 과정을 직접 작성한다
     evaluate(), predict()     ->  eval() + no_grad()로 직접 작성한다
5. 훈련 1번의 순서
     zero_grad -> 순전파 -> loss -> backward -> step

[수식으로 잇기: y = wx + b 에서 가중치 갱신까지]
(1) 순전파     h = wx + b                      <- model(x)
(2) 손실       L = (1/n) Σ (h - y)^2           <- criterion(h, y)
(3) 기울기     L을 w, b로 각각 편미분          <- loss.backward()
      연쇄법칙: dL/dw = dL/dh * dh/dw,  dh/dw = x,  dh/db = 1
      dL/dw = (2/n) Σ (h - y) * x              -> model.weight.grad
      dL/db = (2/n) Σ (h - y)                  -> model.bias.grad
(4) 갱신       w = w - lr * dL/dw              <- optimizer.step()
               b = b - lr * dL/db
      기울기는 loss가 커지는 방향이라서 반대로(-) 움직인다.
      (경사하강법, gradient descent)
(5) (1)~(4)를 epoch만큼 반복하면 L이 줄고 w -> 1, b -> 0에 가까워진다.

[손으로 계산해 보기]  x = [1,2,3], y = [1,2,3], lr = 0.01, 시작 w = 0, b = 0
  (실제 nn.Linear의 시작값은 랜덤. 계산하기 쉽게 0으로 가정)
  h     = [0, 0, 0]
  L     = (1 + 4 + 9) / 3                         = 4.6667
  dL/dw = (2/3) * (-1*1 + -2*2 + -3*3)            = -9.3333
  dL/db = (2/3) * (-1 + -2 + -3)                  = -4.0
  w     = 0 - 0.01 * (-9.3333)                    = 0.0933
  b     = 0 - 0.01 * (-4.0)                       = 0.04
  갱신 후 L = 3.6927  (4.6667에서 줄었다)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#! 1. Data --------------------------------------------------------

x = np.array([1, 2, 3])
y = np.array([1, 2, 3])

x = torch.FloatTensor(x)
y = torch.FloatTensor(y)
print(x)  # ? tensor([1., 2., 3.]) torch.Size([3])
print(x.shape, x.size())  # ? torch.Size([3]) torch.Size([3])

# nn.Linear에 넣으려면 (데이터 수, 특성 수) 모양이어야 한다.
x = x.unsqueeze(1)
print(x)  # ? tensor([[1.], [2.], [3.]])
print(x.shape, x.size())  # ? torch.Size([3, 1]) torch.Size([3, 1])
# ! y도 x와 같은 (3, 1)로 맞춘다. 다르면 broadcasting 되어 loss가 잘못 계산된다.
y = y.unsqueeze(1)

#! 2. 모델 구성 ---------------------------------------------------------

# model = Sequential()              # keras
# model.add(Dense(1, input_dim=1))  # keras
model = nn.Linear(1, 1)  # torch: (입력 특성 1, 출력 특성 1)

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

result = model(torch.Tensor([[4]]))
print("4의 예측값: ", result)
print("4의 예측값: ", result.item())

"""
최종 loss: 0.009312
4의 예측값:  tensor([[4.1934]], grad_fn=<AddmmBackward0>)
4의 예측값:  4.19343376159668
"""
