"""
torch16. MNIST 손글씨 분류: transforms + DataLoader(미니배치) + DNN 클래스

[학습 목표]
- transforms로 이미지를 (784,) 텐서로 바꿔서 DNN에 넣는다.
- DataLoader로 미니배치 훈련을 한다.
- train / val / test를 나누어 쓴다.

[핵심 정리]
1. 데이터: 이미지 28x28 = 784 픽셀, 정답 0 ~ 9 (클래스 10개)
     x: (N, 784) float32      y: (N,) int64   <- 다중 분류 (torch12와 같다)
2. transforms: 데이터를 꺼낼 때마다 자동으로 적용되는 변환. MNIST(..., transform=tranf)
     Compose([...])   변환을 순서대로 묶는다.
     ToTensor()       PIL 이미지 (28, 28) uint8 -> 텐서 (1, 28, 28) float32, 0 ~ 1
     Normalize(평균, 표준편차)   (x - 평균) / 표준편차  (표준화)
     Lambda(함수)     원하는 함수를 변환으로 쓴다. 여기서는 (1, 28, 28) -> (784,)
     transform을 안 넘기면 PIL 이미지가 그대로 나와서 모델에 넣을 수 없다.
3. 미니배치: 6만 개를 한 번에 넣지 않고 BATCH_SIZE개씩 나눠서 넣는다.
     random_split(dataset, [54000, 6000])   데이터셋을 섞어서 둘로 나눈다. (torch09_03)
     DataLoader(dset, batch_size, shuffle)   묶음을 batch씩 꺼내 준다.
     1 epoch = 모든 데이터를 한 번씩 본 것 = (데이터 수 / batch_size)번 갱신
4. 훈련 / 검증 / 테스트
     train  가중치를 학습한다.
     val    epoch마다 성능을 보며 과적합을 확인한다.
     test   마지막에 딱 한 번만 쓴다. (epoch마다 test를 보면 test에 맞추게 된다)
5. 정확도는 "맞힌 개수 / 전체 개수"로 구한다.
     배치별 정확도를 평균내면 마지막 배치(크기가 작음)가 같은 비중이 돼서 어긋난다.
6. 표준화의 평균, 표준편차는 픽셀이 모두 같은 종류라 값 하나씩이다. (0.1307, 0.3081)
     train 이미지 60000장에서 구한 값이다. test 정보는 섞이지 않는다.

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch, GPU 약 2분 30초)
     epoch 10   loss 0.0834   acc 0.9754   val_loss 0.1260   val_acc 0.9633
     최종 test loss 0.1206   test acc 0.9638
     train acc(0.975)가 val acc(0.963)보다 조금 높다. 과적합이 시작되는 신호다.
     transform은 꺼낼 때마다 변환해서 .data로 미리 바꾸는 방법(약 1분)보다 느리다.

[이전 코드에서 고친 것]
- y_test가 train의 정답(60000개)이어서 x_test(10000개)와 개수가 안 맞았다. (에러)
- 만들기만 하고 쓰지 않던 transform(tranf)을 MNIST에 실제로 적용
- 쓰지 않는 import 제거
- test로 매 epoch 평가하던 것을 val로 바꿔서 test는 마지막에 한 번만 평가
- 층을 반복문으로 쌓고 설정값을 위로 모음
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
class DNN(nn.Module):
    def __init__(self, num_features, hidden_dims, num_classes):
        super().__init__()  # 부모(nn.Module) 초기화. 빠뜨리면 에러

        layers = []
        in_dim = num_features
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, num_classes))  # 마지막: Softmax 없음
        self.net = nn.Sequential(*layers)

    def forward(self, x):  # model(x)를 부르면 실행된다
        return self.net(x)  # x: (batch, 784) -> (batch, 10)


model = DNN(784, HIDDEN_DIMS, 10).to(DEVICE)  # 입력 784, 클래스 10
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
