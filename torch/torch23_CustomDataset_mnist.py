"""
torch23. MNIST: 커스텀 데이터셋으로 x, y를 합쳐서 처리 (16_02 복사)

[학습 목표]
- transform 대신 커스텀 Dataset(torch22)으로 MNIST를 처리한다.
- 전처리를 "꺼낼 때마다"(transform)와 "미리 한 번에"(Dataset __init__)로 비교한다.

[핵심 정리]
1. 16_02와 바뀐 것은 데이터 부분뿐이다. 모델, 훈련, 평가 코드는 그대로.
2. MNIST(..., transform 없음)로 원본만 받고 .data, .targets를 꺼낸다.
     .data      (60000, 28, 28) uint8 0 ~ 255
     .targets   (60000,) int64
3. MnistDataset(images, labels)
     __init__      전처리를 전체에 한 번만: /255 -> 표준화 -> (N, 784)
     __len__       데이터 수
     __getitem__   idx번째 (x, y) 한 쌍
4. 커스텀 Dataset도 random_split, DataLoader를 그대로 쓸 수 있다.
     __len__, __getitem__만 있으면 되기 때문이다.
5. 비교
     transform (16_02)        꺼낼 때마다 변환 -> 느리다. 증강(매번 다른 변환)에 쓴다
     커스텀 Dataset (23)      미리 한 번에 변환 -> 빠르다. 대신 메모리에 다 올린다

[실행 결과] (시드 333, Adam lr=1e-4, batch 32, 10 epoch)
                        train acc   val acc   test acc   epoch당
     16_02 transform     0.9754      0.9633    0.9638     약 15초
     23    커스텀        0.9754      0.9633    0.9638     약 5초
     결과가 소수점까지 똑같다. 같은 전처리, 같은 시드 -> 데이터가 완전히 같다.
     전처리를 미리 한 번에 해서 3배쯤 빠르다.
"""

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.datasets import MNIST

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
# ? transform 없이 원본만 받는다. (16_02는 transform=tranf)
path = Path(__file__).parent / "_data" / "torch"
train_raw = MNIST(path, train=True, download=True)  # 60000개
test_raw = MNIST(path, train=False, download=True)  # 10000개
print(train_raw.data.shape, train_raw.targets.shape)  # (60000, 28, 28) (60000,)


#! ==================================================================
#! ★ [핵심] 커스텀 데이터셋: x, y를 받아서 한 쌍으로 합친다 (torch22_03)
#! ==================================================================
class MnistDataset(Dataset):
    def __init__(self, images, labels):
        # ? 전처리는 여기서 전체를 한 번에 한다. (transform은 꺼낼 때마다 한다)
        x = images.float() / 255.0  # (N, 28, 28) uint8 0 ~ 255 -> float32 0 ~ 1
        x = (x - MNIST_MEAN) / MNIST_STD  # 표준화
        self.x = x.reshape(-1, 28 * 28)  # ? (N, 28, 28) -> (N, 784)
        self.y = labels.long()  # ? (N,) 다중분류 정답은 long

    def __len__(self):  # 데이터 수
        return len(self.x)

    def __getitem__(self, idx):  # ? 샘플 1개를 (x, y) 쌍으로
        return self.x[idx], self.y[idx]


#! ==================================================================

full_dataset = MnistDataset(train_raw.data, train_raw.targets)  # 60000개
test_dset = MnistDataset(test_raw.data, test_raw.targets)  # ? test는 test 정답으로

x, label = full_dataset[59999]  # __getitem__
print(x.shape, x.dtype, label)  # torch.Size([784]) torch.float32 tensor(8)

# ? 훈련 / 검증으로 나눈다. 커스텀 데이터셋도 random_split이 그대로 된다
g = torch.Generator().manual_seed(SEED)
train_dset, val_dset = random_split(
    full_dataset, [len(full_dataset) - VAL_SIZE, VAL_SIZE], generator=g
)
print("train / val / test:", len(train_dset), len(val_dset), len(test_dset))
# 54000 6000 10000

# ? 배치를 적용한다. 훈련만 섞고(shuffle=True), 평가는 섞을 필요가 없다.
train_loader = DataLoader(train_dset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dset, batch_size=BATCH_SIZE, shuffle=False)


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
    f"훈련 시작: epoch {EPOCHS}번, epoch마다 {len(train_loader)}번 갱신 (epoch당 약 5초)"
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
