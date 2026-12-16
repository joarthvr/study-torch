"""
torch17_03. 모델 요약: torchsummary, torchinfo

[학습 목표]
- 모델의 층별 출력 shape와 파라미터 수를 표로 확인한다. (keras의 model.summary())
- Conv2d, Linear의 파라미터 수를 직접 계산할 수 있다.

[핵심 정리]
1. print(model): 층 구성만 보인다. shape, 파라미터 수는 안 보인다.
2. torchsummary (pip install torchsummary)
     ts_summary(model, input_size=(1, 56, 56), device="cuda")
     input_size에 batch를 빼고 넣는다. 표에서 batch는 -1로 나온다.
     device는 문자열 "cuda" / "cpu" (기본값 "cuda"라서 CPU면 꼭 지정)
     오래 관리되지 않은 라이브러리. 간단히 볼 때만 쓴다.
3. torchinfo (pip install torchinfo)  <- 실무에서 더 많이 쓴다
     summary(model, input_size=(32, 1, 56, 56))
     input_size에 batch까지 넣는다.
     col_names로 입력 shape, 출력 shape, 파라미터 수 등을 골라 볼 수 있다.
     층이 Sequential 안에 묶인 구조(depth)도 보여 준다.
4. 두 함수 이름이 모두 summary라서 하나는 as로 이름을 바꿔서 import한다.
5. 파라미터 수 계산 (bias 포함)
     Conv2d = (kernel * kernel * in_ch + 1) * out_ch
     Linear = (in + 1) * out
     ReLU, MaxPool, Dropout, Flatten은 학습할 값이 없다 -> 0

[파라미터 수]
     Conv2d(1->32)    (3*3*1  + 1) * 32  =     320
     Conv2d(32->64)   (3*3*32 + 1) * 64  =  18,496
     Conv2d(64->64)   (3*3*64 + 1) * 64  =  36,928
     Linear(3136->128) (3136  + 1) * 128 = 401,536
     Linear(128->10)   (128   + 1) * 10  =   1,290
     합계                                  458,570
     -> Flatten 뒤 첫 Linear가 전체의 약 88%. Conv는 필터를 공유해서 가볍다.
        Flatten 전 크기(7 x 7)를 줄이면 파라미터가 크게 준다.

[shape 흐름] (IMG_SIZE = 56)
     입력                           (batch,  1, 56, 56)
     Conv(1->32)  ReLU Pool Drop    (batch, 32, 28, 28)
     Conv(32->64) ReLU Pool Drop    (batch, 64, 14, 14)
     Conv(64->64) ReLU Pool Drop    (batch, 64,  7,  7)
     Flatten                        (batch, 3136)
     Linear ReLU Dropout            (batch, 128)
     Linear                         (batch, 10)

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch)
     train acc 0.9914, val acc 0.9910, test acc 0.9904
     모델은 17_01과 같다. 결과가 조금 다른 이유:
     torchsummary가 가짜 입력을 torch.rand로 만들어서 난수를 소모하기 때문이다.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchinfo import summary  # pip install torchinfo
from torchsummary import summary as ts_summary  # pip install torchsummary
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

#! 0. 설정 --------------------------------------------------------
# 바꿔 가며 실험할 값은 위로 모은다. 아래 코드는 고치지 않는다.
SEED = 333
BATCH_SIZE = 32  # 한 번에 넣는 데이터 수
EPOCHS = 10
LR = 1e-4  # 0.0001. 학습률
IMG_SIZE = 56  # 28 -> 56으로 키워서 넣는다
CONV_CHANNELS = (32, 64, 64)  # 합성곱 층마다 필터(출력 채널) 개수
FC_DIM = 128  # Flatten 뒤 은닉층 노드 수
DROPOUT = 0.2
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
#! ★ [핵심] CNN은 펴지 않는다: (1, 28, 28) -> (1, 56, 56) 그대로
#! ==================================================================
tranf = Compose(
    [
        ToTensor(),  # ? PIL (28, 28) uint8 -> (1, 28, 28) float32, 0 ~ 1
        Resize(IMG_SIZE),  # ? (1, 28, 28) -> (1, 56, 56)
        Normalize((MNIST_MEAN,), (MNIST_STD,)),  # (x - 평균) / 표준편차
        # Lambda(view(-1)) 없음. 펴면 CNN이 위치 정보를 못 쓴다
    ]
)
#! ==================================================================

# 어디서 실행해도 같은 위치(이 파일 옆 _data 폴더)에 내려받는다. (처음 한 번만)
path = Path(__file__).parent / "_data" / "torch"
full_dataset = MNIST(path, train=True, download=True, transform=tranf)  # 60000개
test_dset = MNIST(path, train=False, download=True, transform=tranf)  # 10000개

x, label = full_dataset[59999]  # 꺼낼 때 transform이 적용된다
print(x.shape, x.dtype, label)  # torch.Size([1, 56, 56]) torch.float32 8
print(full_dataset.data[59999].shape)  # torch.Size([28, 28])  원본 (변환 전 uint8)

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
model = CNN(1, CONV_CHANNELS, IMG_SIZE, FC_DIM, 10, DROPOUT).to(DEVICE)  # 흑백 1채널
print(model)  # 층 구성 확인

# shape 확인: 가짜 이미지 1장을 넣어 본다
dummy = torch.zeros(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)
print("features:", model.features(dummy).shape)  # torch.Size([1, 64, 7, 7])
print("output  :", model(dummy).shape)  # torch.Size([1, 10])

#! ==================================================================
#! ★ [핵심] 모델 요약: torchsummary vs torchinfo
#! ==================================================================
# (1) torchsummary: keras의 model.summary()와 비슷한 표
#     input_size에 batch를 빼고 (채널, 높이, 너비)만 넣는다
ts_summary(model, input_size=(1, IMG_SIZE, IMG_SIZE), device=DEVICE.type)  # ? "cuda"

# (2) torchinfo: 더 많이 쓰인다. batch까지 넣는다
summary(
    model,
    input_size=(BATCH_SIZE, 1, IMG_SIZE, IMG_SIZE),  # ? (batch, 채널, 높이, 너비)
    col_names=("input_size", "output_size", "num_params"),  # 보여 줄 열
    device=DEVICE,
)
#! ==================================================================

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
