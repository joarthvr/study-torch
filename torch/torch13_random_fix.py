import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import random
import numpy as np

# -------------------------- 랜덤 고정 ----------------------------------------
SEED = 1003
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)


USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device: ", DEVICE)
torch.manual_seed(337)  # 가중치 초기값 고정 -> 실행할 때마다 같은 결과

#! 1. 데이터 -----------------------------------------------
datasets = load_iris()
x = datasets.data  # (150, 4)
y = datasets.target  # (150,)  클래스별 50개씩

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    train_size=0.9,
    shuffle=True,
    random_state=337,
    stratify=y,  # 클래스 비율을 유지하면서 나눈다 -> test에 클래스별 5개씩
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
print(x_train.shape, y_train.shape)  # torch.Size([135, 4]) torch.Size([135])
print(x_test.shape, y_test.shape)  # torch.Size([15, 4]) torch.Size([15])

#! 2. 모델구성 -----------------------------------------------------
model = nn.Sequential(
    nn.Linear(4, 64),  # 입력 특성 4
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.ReLU(),
    nn.Linear(16, 3),  # ? 출력 = 클래스 수 3. Softmax는 붙이지 않는다
).to(DEVICE)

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

    hypothesis = model(x)  # (1) 순전파: (135, 3) 클래스별 점수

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
#! ★ [핵심] 점수 -> 클래스 번호: argmax  — 여기부터
#! ==================================================================
with torch.no_grad():
    logits = model(x_test)  # (15, 3)
y_pred = torch.argmax(logits, dim=1)  # (15,)  행마다 가장 큰 점수의 위치
#! ==================================================================
#! ★ [핵심] 점수 -> 클래스 번호: argmax  — 여기까지
#! ==================================================================

# 확률이 보고 싶을 때만 softmax를 쓴다. 한 행의 합은 1
print("첫 번째 데이터의 확률: ", torch.softmax(logits[0], dim=0).tolist())
print("예측: ", y_pred.tolist())
print("정답: ", y_test.tolist())

acc = accuracy_score(y_test.cpu().numpy(), y_pred.cpu().numpy())
print(f"acc: {acc:.4f}")
