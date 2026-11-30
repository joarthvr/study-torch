"""
torch04_01. 선형 회귀: 데이터 -> 모델 -> 훈련

[학습 목표]
- NumPy 데이터를 텐서로 바꾸고 shape를 맞춘다.
- 손실 함수와 optimizer를 정하고 1번 훈련하는 함수를 만든다.

[핵심 정리]
1. FloatTensor: float32 텐서를 만든다.
2. unsqueeze(1): 1번 자리에 크기 1인 차원을 추가한다. (3,) -> (3, 1)
3. nn.Linear(1, 1): torch03과 같은 y = wx + b
4. keras와 비교
     Sequential + Dense        ->  nn.Linear
     compile(loss, optimizer)  ->  criterion, optimizer를 각각 만든다
     fit()                     ->  훈련 과정을 직접 작성한다
5. 훈련 1번의 순서
     zero_grad -> 순전파 -> loss -> backward -> step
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
x = torch.FloatTensor(x).unsqueeze(1)
print(x)  # ? tensor([[1.], [2.], [3.]])
print(x.shape, x.size())  # ? torch.Size([3, 1]) torch.Size([3, 1])
# ! y는 아직 (3,)이다. x처럼 (3, 1)로 맞춰야 loss가 제대로 계산된다.
#   y = y.unsqueeze(1)

#! 2. 모델 구성 ---------------------------------------------------------

# model = Sequential()              # keras
# model.add(Dense(1, input_dim=1))  # keras
model = nn.Linear(1, 1)  # torch: (입력 특성 1, 출력 특성 1)

#! 3. 컴파일 훈련 ---------------------------------------------------------
criterion = nn.MSELoss()  # 손실 함수: 평균 제곱 오차
# optimizer = optim.Adam(model.parameters(), lr=0.01)
# model.parameters(): 갱신할 대상(w, b), lr: 한 번에 갱신하는 크기(학습률)
optimizer = optim.SGD(model.parameters(), lr=0.01)


def train(model, criterian, optimizer, x, y):
    # 기울기는 누적되므로 매번 0으로 초기화하고 시작한다.
    optimizer.zero_grad()

    hypothesis = model(x)  # 순전파: 예측값 계산

    loss = criterian(hypothesis, y)  # ? loss = mse() 시그마(y-hypothesis) ^ 2 /n

    loss.backward()  # ? 기울기(gradient)값까지만 계산.

    optimizer.step()  # ? 가중치 갱신이 적용

    return loss.item()  # 텐서에서 파이썬 숫자만 꺼낸다


#! keras의 model.fit(x, y, epochs=100)에 해당
epochs = 100
# range(1, 100)은 1~99라서 99번 돈다. 100번이면 range(1, epochs + 1)
for epoch in range(1, epochs):
    loss = train(model, criterion, optimizer, x, y)
    # {epoch:3d}: 정수를 3칸에 맞춤, {loss:.6f}: 소수점 아래 6자리
    print(f"epoch: {epoch:3d}/{epochs}, loss: {loss:.6f}")

#! 4. 평가 예측  ---------------------------------------------------------
