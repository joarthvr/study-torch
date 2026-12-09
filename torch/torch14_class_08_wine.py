"""
torch14_class_08. 클래스 모델 연습: 와인 (다중 분류)

[연습 방법]
- "직접 작성" 부분의 TODO만 채운다. 나머지는 완성돼 있다.
- 채우기 전에 실행하면 에러가 난다. (파라미터가 없는 모델이라서)
- 층을 위 구조의 순서대로 정의하면 시드가 같아서 아래 [목표 결과]와 같게 나온다.

[목표 결과]
     test loss: 0.000001   acc: 1.0000
"""

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device: ", DEVICE)
torch.manual_seed(337)  # 가중치 초기값 고정 -> 실행할 때마다 같은 결과

#! 1. 데이터 -----------------------------------------------
# return_X_y=True: (x, y)를 바로 받는다
x, y = load_wine(return_X_y=True)
# x: (178, 13)   y: (178,)  클래스 0, 1, 2

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    train_size=0.9,
    shuffle=True,
    random_state=337,
    stratify=y,  # 클래스 비율을 유지하면서 나눈다
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)  # train 기준으로 평균, 표준편차를 구한다
x_test = scaler.transform(x_test)  # test는 변환만

#! ==================================================================
#! ★ [핵심] 다중 분류의 y: int64(long), shape (N,)
#! ==================================================================
x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)  # unsqueeze 안 한다
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)
#! ==================================================================
#! ★ [핵심] 다중 분류의 y: int64(long), shape (N,)
#! ==================================================================
print(x_train.shape, y_train.shape)  # torch.Size([160, 13]) torch.Size([160])
print(x_test.shape, y_test.shape)  # torch.Size([18, 13]) torch.Size([18])


#! 2. 모델 구성 ---------------------------------------------------------
#! ==================================================================
#! ★ [직접 작성] 클래스로 모델 만들기
#! 만들 구조: 13 -> 64 -> 32 -> 32 -> 16 -> 3  (층 사이마다 ReLU)
#! ==================================================================
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        # TODO 1. 부모 클래스 초기화
        # TODO 2. 층과 활성화 함수 정의 (위 구조 순서대로)
        pass

    def forward(self, x):
        # TODO 3. 정의한 층을 순서대로 연결하고 결과를 return
        pass


#! ==================================================================
#! ★ [직접 작성] 클래스로 모델 만들기
#! ==================================================================
model = Model(13, 3).to(DEVICE)

#! 3. 컴파일 훈련 ---------------------------------------------------------
#! ==================================================================
#! ★ [핵심] 다중 분류 손실 함수: CrossEntropyLoss
#! ==================================================================
criterion = nn.CrossEntropyLoss()  # 스파스 카테고리컬 엔트로피
#! ==================================================================
#! ★ [핵심] 다중 분류 손실 함수: CrossEntropyLoss
#! ==================================================================
optimizer = optim.Adam(model.parameters(), lr=0.01)


def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)  # (1) 순전파: (160, 3) 클래스별 점수

    loss = criterion(hypothesis, y)  # ? (2) 점수 (N, 3)와 정답 번호 (N,)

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

#! ==================================================================
#! ★ [핵심] 점수 -> 클래스 번호: argmax
#! ==================================================================
with torch.no_grad():
    logits = model(x_test)  # (18, 3)
y_pred = torch.argmax(logits, dim=1)  # (18,)  행마다 가장 큰 점수의 위치
#! ==================================================================
#! ★ [핵심] 점수 -> 클래스 번호: argmax
#! ==================================================================

# 확률이 보고 싶을 때만 softmax를 쓴다. 한 행의 합은 1
print("첫 번째 데이터의 확률: ", torch.softmax(logits[0], dim=0).tolist())
print("예측: ", y_pred.tolist())
print("정답: ", y_test.tolist())

acc = accuracy_score(y_test.cpu().numpy(), y_pred.cpu().numpy())
print(f"acc: {acc:.4f}")
