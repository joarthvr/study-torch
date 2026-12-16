"""
torch16_03. MNIST + 드롭아웃(Dropout)

[학습 목표]
- 드롭아웃으로 과적합을 줄인다.
- model.train()과 model.eval()이 왜 필요한지 안다.

[핵심 정리]
1. nn.Dropout(p): 훈련 때 뉴런 출력을 p 확률로 0으로 만든다. (p=0.2 -> 20% 끔)
     매 배치마다 꺼지는 뉴런이 바뀐다.
     -> 특정 뉴런에 기대지 못해서 일반화가 잘 된다. (과적합 감소)
2. 남은 값은 1 / (1 - p)배로 키운다. (p=0.2면 1.25배)
     -> 끈 만큼 합이 줄지 않게 해서, 평가 때 그대로 써도 크기가 맞는다.
3. 훈련 / 평가 모드
     model.train()   드롭아웃 켜짐 (무작위로 끈다)
     model.eval()    드롭아웃 꺼짐 (모든 뉴런 사용, 결과가 매번 같다)
     eval()을 빼먹으면 평가할 때도 뉴런이 꺼져서 점수가 낮고 매번 달라진다.
4. 위치: 은닉층의 활성화 함수 뒤.  Linear -> ReLU -> Dropout
     출력층 뒤에는 넣지 않는다.
5. 드롭아웃이 있으면 train acc가 val acc보다 낮게 나올 수 있다.
     train acc는 뉴런을 끈 상태에서 잰 값이기 때문이다.

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch)
                 train acc   val acc   test acc
     16_02 없음   0.9754      0.9633    0.9638
     16_03 0.2    0.9601      0.9640    0.9672
     드롭아웃을 넣으니 train acc는 내려가고 val, test acc는 조금 올랐다.
     train과 val의 차이(과적합)가 0.012 -> -0.004로 줄었다.
     10 epoch라 차이가 작다. EPOCHS를 늘려서 16_02와 비교해 보면 효과가 더 잘 보인다.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Lambda, Normalize, ToTensor

#! 0. 설정 --------------------------------------------------------
# 바꿔 가며 실험할 값은 위로 모은다. 아래 코드는 고치지 않는다.
SEED = 333
BATCH_SIZE = 32  # 한 번에 넣는 데이터 수
EPOCHS = 10
LR = 1e-4  # 0.0001. 학습률
HIDDEN_DIMS = (128, 128, 64, 64, 32)
DROPOUT = 0.2  # 드롭아웃 비율. 0이면 드롭아웃 없음 (16_02와 같다)
VAL_SIZE = 6000  # train 60000개 중 검증(val)용으로 떼어 놓는 개수
MNIST_MEAN, MNIST_STD = 0.1307, 0.3081  # 픽셀(0 ~ 1)의 평균, 표준편차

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
#! ==================================================================
#! ★ [핵심] transforms: 꺼낼 때마다 자동으로 변환
#! ==================================================================
tranf = Compose(
    [
        ToTensor(),  # ? PIL (28, 28) uint8 -> (1, 28, 28) float32, 0 ~ 1
        Normalize((MNIST_MEAN,), (MNIST_STD,)),  # (x - 평균) / 표준편차
        Lambda(lambda x: x.view(-1)),  # ? (1, 28, 28) -> (784,)
    ]
)
#! ==================================================================
#! ★ [핵심] transforms: 꺼낼 때마다 자동으로 변환
#! ==================================================================

# 어디서 실행해도 같은 위치(이 파일 옆 _data 폴더)에 내려받는다. (처음 한 번만)
path = Path(__file__).parent / "_data" / "torch"
full_dataset = MNIST(path, train=True, download=True, transform=tranf)  # 60000개
test_dset = MNIST(path, train=False, download=True, transform=tranf)  # 10000개

x, label = full_dataset[59999]  # 꺼낼 때 transform이 적용된다
print(x.shape, x.dtype, label)  # torch.Size([784]) torch.float32 8
print(full_dataset.data[59999].shape)  # torch.Size([28, 28])  원본 (변환 전 uint8)

# ? 훈련 / 검증으로 나눈다. 같은 시드 -> 매번 같게 나뉜다. (torch09_03)
g = torch.Generator().manual_seed(SEED)
train_dset, val_dset = random_split(
    full_dataset, [len(full_dataset) - VAL_SIZE, VAL_SIZE], generator=g
)
print("train / val / test:", len(train_dset), len(val_dset), len(test_dset))
# 54000 6000 10000

# ? 배치를 적용한다. 훈련만 섞고(shuffle=True), 평가는 섞을 필요가 없다.
# 54000개 / 32 = 1688번 (마지막 배치는 22개) -> len(train_loader) = 1688
train_loader = DataLoader(train_dset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dset, batch_size=BATCH_SIZE, shuffle=False)

# [참고] transform 없이 .data를 직접 텐서로 바꾸는 방법 (더 빠르다)
#   x = dataset.data.float() / 255.0     # (60000, 28, 28)
#   x = (x - MNIST_MEAN) / MNIST_STD
#   x = x.reshape(-1, 784)               # -1: 나머지는 알아서
#   y = dataset.targets                  # test는 test_dataset.targets (train 것 X)
# 그 뒤 TensorDataset(x, y)로 묶어서 DataLoader에 넣는다.


#! 2. 모델 -------------------------------------------------------
#! ==================================================================
#! ★ [핵심] 은닉층마다 Linear -> ReLU -> Dropout
#! ==================================================================
class DNN(nn.Module):
    def __init__(self, num_features, hidden_dims, num_classes, dropout):
        super().__init__()  # 부모(nn.Module) 초기화. 빠뜨리면 에러

        layers = []
        in_dim = num_features
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))  # ? 훈련 때만 dropout 비율만큼 끈다
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_classes))  # 출력층: Dropout, Softmax 없음
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # model(x)를 부르면 실행된다
        return self.net(x)  # x: (batch, 784) -> (batch, 10)


#! ==================================================================
#! ★ [핵심] 은닉층마다 Linear -> ReLU -> Dropout
#! ==================================================================
model = DNN(784, HIDDEN_DIMS, 10, DROPOUT).to(DEVICE)  # 입력 784, 클래스 10
print(model)  # 층 구성 확인

#! 3. 컴파일, 훈련 -------------------------------------------------
criterion = nn.CrossEntropyLoss()  # 다중 분류 (Softmax 포함)
optimizer = optim.Adam(model.parameters(), lr=LR)


def train(model, criterion, optimizer, loader):
    model.train()  # 훈련 모드
    total_loss, correct, total = 0.0, 0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()
        hypothesis = model(x_batch)  # (1) 순전파: (batch, 10) 클래스별 점수
        loss = criterion(
            hypothesis, y_batch
        )  # ? (2) 점수 (batch, 10)와 정답 번호 (batch,)
        loss.backward()  # ? (3) 기울기(gradient) 계산
        optimizer.step()  # ? (4) 가중치 갱신. 배치마다 한 번씩

        # ? loss는 배치 평균이므로 배치 크기를 곱해서 합친다. (마지막 배치가 작아서)
        total_loss += loss.item() * len(y_batch)
        # 점수가 가장 큰 클래스 == 정답 -> 맞힌 개수
        correct += (torch.argmax(hypothesis, dim=1) == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total  # 평균 loss, 정확도


#! 평가: 기울기 기록을 끄고(no_grad) 평가 모드(eval)로 바꾼다
@torch.no_grad()  # 함수 전체에서 기울기 기록 끔 (with torch.no_grad()와 같다)
def evaluate(model, criterion, loader):
    model.eval()  # ? 평가 모드. Dropout, BatchNorm의 동작이 평가용으로 바뀐다
    total_loss, correct, total = 0.0, 0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)  # (예측, 정답) 순서

        total_loss += loss.item() * len(y_batch)
        correct += (torch.argmax(hypothesis, dim=1) == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total


#! keras의 model.fit(..., validation_data=val)에 해당
print(
    f"훈련 시작: epoch {EPOCHS}번, epoch마다 {len(train_loader)}번 갱신 (epoch당 약 15초)"
)
for epoch in range(1, EPOCHS + 1):
    start = time.time()  # epoch 시작 시각
    train_loss, train_acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, val_loader)  # ? test가 아니라 val
    print(
        f"epoch: {epoch:2d}/{EPOCHS}, loss: {train_loss:.4f}, acc: {train_acc:.4f}, "
        f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}, "
        f"{time.time() - start:.1f}초"  # 이 epoch에 걸린 시간
    )

#! 4. 평가, 예측 -------------------------------------------------
# ? test는 여기서 딱 한 번만 쓴다. (epoch마다 보면 test에 맞추게 된다)
test_loss, test_acc = evaluate(model, criterion, test_loader)
print("======================")
print(f"최종 test loss: {test_loss:.4f}")
print(f"최종 test acc : {test_acc:.4f}")
