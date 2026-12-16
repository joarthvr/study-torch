"""
torch17_05. cifar10: CNN

[학습 목표]
- 컬러 이미지 (3, 32, 32)를 펴지 않고 CNN에 넣는다.
- DNN(16_05)과 비교해서 CNN이 이미지에 왜 좋은지 확인한다.

[핵심 정리]
1. 17_01(MNIST)과 달라지는 점
                     17_01 MNIST        cifar10
     입력 채널       1 (흑백)           3 (컬러) -> 첫 Conv2d(3, 32)
     IMG_SIZE        56 (Resize)        32 (원본 그대로, Resize 없음)
     Normalize       값 1개씩           채널마다 값 3개씩
     Flatten 크기    64 * 7 * 7         64 * 4 * 4 = 1024
     출력 크기       10                 10
2. IN_CHANNELS, IMG_SIZE, NUM_CLASSES만 바꾸면 CNN 클래스는 그대로 쓴다.
     flat_dim을 크기에서 계산하게 만들어 둔 덕분이다.
3. 3x3 필터는 채널 3개를 한꺼번에 본다. 필터 1개의 가중치 = 3 * 3 * 3 = 27개 (+ bias)
4. DNN은 이미지를 펴서 위치 정보를 잃었다. CNN은 이웃 픽셀을 함께 보므로
     같은 10 epoch에서 정확도가 크게 오른다.

[shape 흐름] (IMG_SIZE = 32)
     입력                           (batch,  3, 32, 32)
     Conv(3->32)  ReLU Pool Drop    (batch, 32, 16, 16)
     Conv(32->64) ReLU Pool Drop    (batch, 64,  8,  8)
     Conv(64->64) ReLU Pool Drop    (batch, 64,  4,  4)
     Flatten                        (batch, 1024)
     Linear ReLU Dropout            (batch, 128)
     Linear                         (batch, 10)

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch)
                 train acc   val acc   test acc
     16_05 DNN    0.5910      0.5512    0.5511
     17_05 CNN    0.6239      0.6586    0.6578
     DNN -> CNN으로 test acc가 0.551 -> 0.658로 올랐다. (epoch당 약 12초)
     DNN은 train > val (과적합)이었는데, CNN은 train < val이다.
     val acc가 마지막 epoch까지 계속 오르는 중 -> 아직 덜 배웠다.
     EPOCHS를 늘리거나 LR을 1e-3으로 올려 보는 게 다음 실험이다.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, Normalize, ToTensor

#! 0. 설정 --------------------------------------------------------
# 바꿔 가며 실험할 값은 위로 모은다. 아래 코드는 고치지 않는다.
SEED = 333
BATCH_SIZE = 32  # 한 번에 넣는 데이터 수
EPOCHS = 10
LR = 1e-4  # 0.0001. 학습률
IN_CHANNELS = 3  # 컬러 (R, G, B)
IMG_SIZE = 32  # 원본 크기 그대로
CONV_CHANNELS = (32, 64, 64)  # 합성곱 층마다 필터(출력 채널) 개수
FC_DIM = 128  # Flatten 뒤 은닉층 노드 수
DROPOUT = 0.2
VAL_SIZE = 5000  # train 50000개 중 검증(val)용으로 떼어 놓는 개수
NUM_CLASSES = 10
# 채널(R, G, B)별 픽셀(0 ~ 1)의 평균, 표준편차
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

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
#! ★ [핵심] CNN은 펴지 않는다: (3, 32, 32) 그대로
#! ==================================================================
tranf = Compose(
    [
        ToTensor(),  # ? PIL (32, 32, 3) uint8 -> (3, 32, 32) float32, 0 ~ 1
        Normalize(CIFAR10_MEAN, CIFAR10_STD),  # ? 채널마다 (x - 평균) / 표준편차
        # 펴지 않는다. (3, 32, 32) 그대로 CNN에 넣는다
    ]
)
#! ==================================================================

# 어디서 실행해도 같은 위치(이 파일 옆 _data 폴더)에 내려받는다. (처음 한 번만)
path = Path(__file__).parent / "_data" / "torch"
path = Path(__file__).parent / "_data" / "torch"
full_dataset = CIFAR10(path, train=True, download=True, transform=tranf)  # 50000개
test_dset = CIFAR10(path, train=False, download=True, transform=tranf)  # 10000개

x, label = full_dataset[0]  # 꺼낼 때 transform이 적용된다
print(x.shape, x.dtype, label, full_dataset.classes[label])
# torch.Size([3, 32, 32]) torch.float32 6 frog
print(full_dataset.data.shape)  # (50000, 32, 32, 3)  원본 numpy, 채널이 맨 뒤
print("클래스 수:", len(full_dataset.classes))  # 10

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
        flat_dim = in_ch * size * size  # ? 64 * 4 * 4 = 1024
        self.classifier = nn.Sequential(
            nn.Flatten(),  # ? (batch, 64, 4, 4) -> (batch, 1024)
            nn.Linear(flat_dim, fc_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_dim, num_classes),  # 출력층: Softmax 없음
        )

    def forward(self, x):  # x: (batch, 3, 32, 32)
        x = self.features(x)  # (batch, 64, 4, 4)
        return self.classifier(x)  # (batch, 10)


#! ==================================================================
model = CNN(IN_CHANNELS, CONV_CHANNELS, IMG_SIZE, FC_DIM, NUM_CLASSES, DROPOUT).to(
    DEVICE
)
print(model)  # 층 구성 확인

# shape 확인: 가짜 이미지 1장을 넣어 본다
dummy = torch.zeros(1, IN_CHANNELS, IMG_SIZE, IMG_SIZE, device=DEVICE)
print("features:", model.features(dummy).shape)  # torch.Size([1, 64, 4, 4])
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
