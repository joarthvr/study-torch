"""
torch16_06. cifar100 컬러 이미지 분류: DNN + 드롭아웃

[학습 목표]
- 컬러 이미지(채널 3개)를 DNN에 넣는다.
- MNIST와 무엇이 달라지는지 안다.

[핵심 정리]
1. 데이터: 컬러 이미지 32x32, 채널 3개(R, G, B)
     train 50000장, test 10000장, 클래스 100개  (사과, 물고기, 아기, 곰 ... 100종류)
     입력 크기 = 3 x 32 x 32 = 3072   (MNIST는 1 x 28 x 28 = 784)
2. MNIST와 달라지는 점
                     MNIST              cifar100
     채널            1 (흑백)           3 (컬러)
     Normalize       값 1개씩           채널마다 값 3개씩
     입력 크기       784                3072
     출력 크기       10                 100
     .data           텐서 (N, 28, 28)   numpy (N, 32, 32, 3)  <- 채널이 맨 뒤
     .targets        텐서               리스트
3. ToTensor()는 (32, 32, 3) -> (3, 32, 32)로 채널을 맨 앞으로 옮긴다. (파이토치 규칙)
     그래서 view(-1)로 펴면 R 1024개, G 1024개, B 1024개 순서가 된다.
4. Normalize((평균 R, G, B), (표준편차 R, G, B)): 채널마다 따로 표준화한다.
     평균, 표준편차는 train 50000장에서 구한 값이다.
5. 한계: DNN은 이미지를 한 줄로 펴서 "옆 픽셀"이라는 위치 정보를 잃는다.
     그래서 MNIST(0.96)보다 정확도가 훨씬 낮다. -> 다음 단원 CNN이 이 문제를 푼다.
6. CIFAR10과 이미지 수는 같은데 클래스가 100개다.
     클래스 하나당 train 500장뿐이라 훨씬 어렵다. (CIFAR10은 5000장)
     찍기만 해도 맞히는 확률이 1% (CIFAR10은 10%)

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch, GPU 약 2분)
     epoch 10   train acc 0.2324   val acc 0.2418
     최종 test loss 3.1760   test acc 0.2396
     찍기(1%)의 약 24배지만 CIFAR10(0.55)보다 훨씬 낮다.
     loss가 계속 내려가는 중이라 EPOCHS를 늘리면 더 오를 여지가 있다.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import CIFAR100
from torchvision.transforms import Compose, Lambda, Normalize, ToTensor

#! 0. 설정 --------------------------------------------------------
# 바꿔 가며 실험할 값은 위로 모은다. 아래 코드는 고치지 않는다.
SEED = 333
BATCH_SIZE = 32  # 한 번에 넣는 데이터 수
EPOCHS = 10
LR = 1e-4  # 0.0001. 학습률
HIDDEN_DIMS = (512, 256, 128)  # 입력이 3072라서 MNIST보다 넓게
DROPOUT = 0.2  # 드롭아웃 비율. 0이면 드롭아웃 없음
VAL_SIZE = 5000  # train 50000개 중 검증(val)용으로 떼어 놓는 개수
INPUT_DIM = 3 * 32 * 32  # 3072 = 채널 x 높이 x 너비
NUM_CLASSES = 100
# 채널(R, G, B)별 픽셀(0 ~ 1)의 평균, 표준편차
CIFAR100_MEAN = (0.5071, 0.4865, 0.4409)
CIFAR100_STD = (0.2673, 0.2564, 0.2762)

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
#! ★ [핵심] 컬러 이미지 transforms: 채널마다 표준화
#! ==================================================================
tranf = Compose(
    [
        ToTensor(),  # ? PIL (32, 32, 3) uint8 -> (3, 32, 32) float32, 0 ~ 1
        Normalize(CIFAR100_MEAN, CIFAR100_STD),  # ? 채널마다 (x - 평균) / 표준편차
        Lambda(lambda x: x.view(-1)),  # (3, 32, 32) -> (3072,)
    ]
)
#! ==================================================================
#! ★ [핵심] 컬러 이미지 transforms: 채널마다 표준화
#! ==================================================================

# 어디서 실행해도 같은 위치(이 파일 옆 _data 폴더)에 내려받는다. (처음 한 번만, 약 170MB)
path = Path(__file__).parent / "_data" / "torch"
full_dataset = CIFAR100(path, train=True, download=True, transform=tranf)  # 50000개
test_dset = CIFAR100(path, train=False, download=True, transform=tranf)  # 10000개

x, label = full_dataset[0]  # 꺼낼 때 transform이 적용된다
print(x.shape, x.dtype, label, full_dataset.classes[label])
# torch.Size([3072]) torch.float32 19 cattle
print(full_dataset.data.shape)  # (50000, 32, 32, 3)  원본 numpy, 채널이 맨 뒤
print("클래스 수:", len(full_dataset.classes))  # 100

# ? 훈련 / 검증으로 나눈다. 같은 시드 -> 매번 같게 나뉜다. (torch09_03)
g = torch.Generator().manual_seed(SEED)
train_dset, val_dset = random_split(
    full_dataset, [len(full_dataset) - VAL_SIZE, VAL_SIZE], generator=g
)
print("train / val / test:", len(train_dset), len(val_dset), len(test_dset))
# 45000 5000 10000

# ? 배치를 적용한다. 훈련만 섞고(shuffle=True), 평가는 섞을 필요가 없다.
# 45000개 / 32 = 1407번 (마지막 배치는 8개) -> len(train_loader) = 1407
train_loader = DataLoader(train_dset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dset, batch_size=BATCH_SIZE, shuffle=False)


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
        return self.net(x)  # x: (batch, 3072) -> (batch, 100)


#! ==================================================================
#! ★ [핵심] 은닉층마다 Linear -> ReLU -> Dropout
#! ==================================================================
model = DNN(INPUT_DIM, HIDDEN_DIMS, NUM_CLASSES, DROPOUT).to(DEVICE)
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
        hypothesis = model(x_batch)  # (1) 순전파: (batch, 100) 클래스별 점수
        loss = criterion(
            hypothesis, y_batch
        )  # ? (2) 점수 (batch, 100)와 정답 번호 (batch,)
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
print(f"훈련 시작: epoch {EPOCHS}번, epoch마다 {len(train_loader)}번 갱신")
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
