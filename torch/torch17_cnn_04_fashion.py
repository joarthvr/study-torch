"""
torch17_04. FashionMNIST: CNN

[학습 목표]
- 17_01 CNN을 FashionMNIST에 그대로 써 본다.
- DNN(16_04)과 CNN의 차이를 옷 이미지에서 비교한다.

[핵심 정리]
1. 17_01에서 바꾼 것은 데이터셋 이름(FashionMNIST)과 Normalize 값뿐이다.
     모양(1, 28, 28)이 MNIST와 같아서 모델, 훈련 코드는 그대로 쓴다.
2. 옷은 숫자보다 어렵다. 셔츠, 티셔츠, 코트, 풀오버처럼 모양이 비슷한 클래스가 많다.
     CNN은 옷깃, 소매 같은 부분 모양(특징)을 필터로 잡아서 DNN보다 잘 구분한다.

[shape 흐름] (IMG_SIZE = 56)
     입력                           (batch,  1, 56, 56)
     Conv(1->32)  ReLU Pool Drop    (batch, 32, 28, 28)
     Conv(32->64) ReLU Pool Drop    (batch, 64, 14, 14)
     Conv(64->64) ReLU Pool Drop    (batch, 64,  7,  7)
     Flatten                        (batch, 3136)
     Linear ReLU Dropout            (batch, 128)
     Linear                         (batch, 10)

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch)
                 train acc   val acc   test acc
     16_04 DNN    0.8663      0.8717    0.8649
     17_04 CNN    0.9120      0.9098    0.9071
     DNN -> CNN으로 test acc가 0.865 -> 0.907로 올랐다. (epoch당 약 18초)
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

#! 0. 설정 --------------------------------------------------------
# 바꿔 가며 실험할 값은 위로 모은다. 아래 코드는 고치지 않는다.
SEED = 333
BATCH_SIZE = 32  # 한 번에 넣는 데이터 수
EPOCHS = 10
LR = 1e-4  # 0.0001. 학습률
IN_CHANNELS = 1  # 흑백
IMG_SIZE = 56  # 28 -> 56으로 키워서 넣는다 (17_01과 같게)
CONV_CHANNELS = (32, 64, 64)  # 합성곱 층마다 필터(출력 채널) 개수
FC_DIM = 128  # Flatten 뒤 은닉층 노드 수
DROPOUT = 0.2
VAL_SIZE = 6000  # train 60000개 중 검증(val)용으로 떼어 놓는 개수
NUM_CLASSES = 10
FASHION_MEAN, FASHION_STD = 0.2860, 0.3530  # 픽셀(0 ~ 1)의 평균, 표준편차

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
#! ★ [핵심] CNN은 펴지 않는다: (1, 28, 28) -> (1, 56, 56) 그대로
#! ==================================================================
tranf = Compose(
    [
        ToTensor(),  # ? PIL (28, 28) uint8 -> (1, 28, 28) float32, 0 ~ 1
        Resize(IMG_SIZE),  # ? (1, 28, 28) -> (1, 56, 56)
        Normalize((FASHION_MEAN,), (FASHION_STD,)),  # (x - 평균) / 표준편차
    ]
)
#! ==================================================================

# 어디서 실행해도 같은 위치(이 파일 옆 _data 폴더)에 내려받는다. (처음 한 번만)
path = Path(__file__).parent / "_data" / "torch"
path = Path(__file__).parent / "_data" / "torch"
full_dataset = FashionMNIST(path, train=True, download=True, transform=tranf)
test_dset = FashionMNIST(path, train=False, download=True, transform=tranf)

x, label = full_dataset[59999]  # 꺼낼 때 transform이 적용된다
print(x.shape, x.dtype, label, full_dataset.classes[label])
# torch.Size([1, 56, 56]) torch.float32 5 Sandal

# ? 훈련 / 검증으로 나눈다. 같은 시드 -> 매번 같게 나뉜다. (torch09_03)
g = torch.Generator().manual_seed(SEED)
train_dset, val_dset = random_split(
    full_dataset, [len(full_dataset) - VAL_SIZE, VAL_SIZE], generator=g
)
print("train / val / test:", len(train_dset), len(val_dset), len(test_dset))
# 54000 6000 10000

train_loader = DataLoader(train_dset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dset, batch_size=BATCH_SIZE, shuffle=False)


#! 2. 모델 -------------------------------------------------------
#! ==================================================================
#! ★ [핵심] Conv -> ReLU -> MaxPool 반복 (특징 추출), Flatten -> Linear (분류)
#! ==================================================================
class CNN(nn.Module):
    def __init__(
        self, in_channels, conv_channels, img_size, fc_dim, num_classes, dropout
    ):
        super().__init__()  # 부모(nn.Module) 초기화. 빠뜨리면 에러

        # (1) 특징 추출부: 블록마다 채널은 늘고 크기는 절반
        layers = []
        in_ch, size = in_channels, img_size
        for out_ch in conv_channels:
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=1))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(kernel_size=(2, 2), stride=2))  # ? 크기 절반
            layers.append(nn.Dropout(dropout))  # 설정값(DROPOUT)을 쓴다
            in_ch, size = out_ch, size // 2  # ? 다음 층 입력 채널, 줄어든 크기
        self.features = nn.Sequential(*layers)

        # (2) 분류부: 마지막에만 펴서 Linear
        flat_dim = in_ch * size * size  # ? 64 * 7 * 7 = 3136
        self.classifier = nn.Sequential(
            nn.Flatten(),  # ? (batch, 64, 7, 7) -> (batch, 3136)
            nn.Linear(flat_dim, fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, num_classes),  # 출력층: Softmax 없음
        )

    def forward(self, x):  # x: (batch, 1, 56, 56)
        x = self.features(x)  # (batch, 64, 7, 7)
        return self.classifier(x)  # (batch, 10)


#! ==================================================================
model = CNN(IN_CHANNELS, CONV_CHANNELS, IMG_SIZE, FC_DIM, NUM_CLASSES, DROPOUT).to(
    DEVICE
)
print(model)  # 층 구성 확인

# shape 확인: 가짜 이미지 1장을 넣어 본다
dummy = torch.zeros(1, IN_CHANNELS, IMG_SIZE, IMG_SIZE, device=DEVICE)
print("features:", model.features(dummy).shape)  # torch.Size([1, 64, 7, 7])
print("output  :", model(dummy).shape)  # torch.Size([1, 10])

#! 3. 컴파일, 훈련 -------------------------------------------------
criterion = nn.CrossEntropyLoss()  # 다중 분류 (Softmax 포함)
optimizer = optim.Adam(model.parameters(), lr=LR)


def train(model, criterion, optimizer, loader):
    model.train()  # 훈련 모드 (Dropout 켜짐)
    total_loss, correct, total = 0.0, 0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()
        hypothesis = model(x_batch)  # (1) 순전파: (batch, 10) 클래스별 점수
        loss = criterion(hypothesis, y_batch)  # ? (2) 점수 (batch, 10), 정답 (batch,)
        loss.backward()  # ? (3) 기울기(gradient) 계산
        optimizer.step()  # ? (4) 가중치 갱신. 배치마다 한 번씩

        # ? loss는 배치 평균이므로 배치 크기를 곱해서 합친다. (마지막 배치가 작아서)
        total_loss += loss.item() * len(y_batch)
        correct += (torch.argmax(hypothesis, dim=1) == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total  # 평균 loss, 정확도


@torch.no_grad()  # 함수 전체에서 기울기 기록 끔
def evaluate(model, criterion, loader):
    model.eval()  # ? 평가 모드 (Dropout 꺼짐)
    total_loss, correct, total = 0.0, 0, 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        total_loss += loss.item() * len(y_batch)
        correct += (torch.argmax(hypothesis, dim=1) == y_batch).sum().item()
        total += len(y_batch)

    return total_loss / total, correct / total


print(f"훈련 시작: epoch {EPOCHS}번, epoch마다 {len(train_loader)}번 갱신")
for epoch in range(1, EPOCHS + 1):
    start = time.time()  # epoch 시작 시각
    train_loss, train_acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, val_loader)  # ? test가 아니라 val
    print(
        f"epoch: {epoch:2d}/{EPOCHS}, loss: {train_loss:.4f}, acc: {train_acc:.4f}, "
        f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}, "
        f"{time.time() - start:.1f}초"
    )

#! 4. 평가, 예측 -------------------------------------------------
# ? test는 여기서 딱 한 번만 쓴다.
test_loss, test_acc = evaluate(model, criterion, test_loader)
print("======================")
print(f"최종 test loss: {test_loss:.4f}")
print(f"최종 test acc : {test_acc:.4f}")
