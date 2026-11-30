#! Pytorch 2.0부터 사용 가능
"""
torch03. 기본 장치 설정과 선형 모델

[학습 목표]
- torch.set_default_device()로 기본 장치를 한 번에 정한다.
- nn.Linear로 선형 모델을 만들고 순전파(forward)를 해본다.

[핵심 정리]
1. set_default_device(device): 이후에 새로 만드는 텐서와 모델 파라미터가
   그 장치에 생긴다. torch02처럼 일일이 .cuda()를 붙이지 않아도 된다.
2. nn.Linear(입력 특성 수, 출력 특성 수): y = wx + b
   w(가중치)와 b(편향)는 랜덤하게 초기화된다.
3. 가설(hypothesis): 모델이 입력을 받아 내놓은 예측값.
"""

import torch
import torch.nn as nn

# GPU가 있으면 "cuda", 없으면 "cpu" -> 어느 PC에서든 돌아간다
device = "cuda" if torch.cuda.is_available() else "cpu"

# 반드시 텐서와 모델을 만들기 "전에" 설정한다. 이미 만든 것은 옮겨지지 않는다.
torch.set_default_device(device)

#! 1. Data -------------------------------------------------------
# shape (3, 1) = (데이터 3개, 특성 1개)
# nn.Linear는 마지막 차원을 특성 수로 보기 때문에 [1, 2, 3]이 아니라 이렇게 쓴다.
x = torch.tensor([[1.0], [2.0], [3.0]])

# 정답(target). y = 2x 관계
y = torch.tensor([[2.0], [4.0], [6.0]])

#! 2. Model -------------------------------------------------------

model = nn.Linear(1, 1)  # ? y = wx + b

# model(x)를 호출하면 forward가 실행된다. 결과 shape도 (3, 1)
# 아직 학습 전이라 예측값은 y와 다르고, 실행할 때마다 달라진다.
hypothesis = model(x)

print(x.device, y.device)  # cuda:0 cuda:0
print(hypothesis.device)  # cuda:0


# [다음 단계] 학습하려면
#   준비 (한 번)
#     criterion = nn.MSELoss()                              # 손실 함수
#     optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
#   반복 (epoch마다)
#     optimizer.zero_grad()            # 1) 이전 기울기 초기화 (안 하면 계속 누적)
#     loss = criterion(model(x), y)    # 2) 순전파 + loss 계산
#     loss.backward()                  # 3) 기울기 계산
#     optimizer.step()                 # 4) w, b 갱신
