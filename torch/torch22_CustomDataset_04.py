import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

#! 0. 설정 --------------------------------------------------------
SEED = 333
BATCH_SIZE = 2
torch.manual_seed(SEED)  # shuffle 순서 고정

# 22_01: 데이터를 클래스 안에 직접 적었다 -> 다른 데이터에 못 쓴다
# 22_02: TensorDataset(x, y) -> 편하지만 꺼낼 때 가공(변환)을 못 넣는다
# 22_03: x, y를 밖에서 받는 커스텀 Dataset -> 어떤 데이터든, 가공도 자유
# 22_04: 이진분류용. y를 (N, 1) float로 만든다 (BCELoss 형태)


#! 1. 데이터 ------------------------------------------------------
x = [[1.0], [2.0], [3.0], [4.0], [5.0]]  # 리스트, numpy, 텐서 아무거나 OK
y = [0, 1, 0, 1, 0]  # 이진분류 정답 0 / 1


#! 2. 커스텀 데이터셋 --------------------------------------------
#! ==================================================================
#! ★ [핵심] Dataset을 상속하고 __init__, __len__, __getitem__ 3개를 만든다
#! ==================================================================
class MyDataSet(Dataset):
    def __init__(self, x, y):  # ? 데이터를 밖에서 받는다 (22_01은 안에 고정)
        # ? 여기서 한 번에 텐서로 바꿔 둔다. (__getitem__마다 바꾸면 느리다)
        self.x = torch.tensor(x, dtype=torch.float32)  # (5, 1) 입력은 float
        # self.y = torch.tensor(y, dtype=torch.long)  # (5,) 다중분류(CrossEntropyLoss)용
        # ? 이진분류: BCELoss는 예측 (batch, 1)과 정답 모양, 타입이 같아야 한다
        #   long -> float32, (5,) -> (5, 1)
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)  # ? (5, 1)

    def __len__(self):  # ? len(dataset). DataLoader가 배치 수를 계산할 때 쓴다
        return len(self.x)

    def __getitem__(self, idx):  # ? dataset[idx]. 샘플 1개를 (x, y)로 돌려준다
        # 꺼낼 때 가공하려면 여기에 넣는다. (예: 정규화, 노이즈, 이미지 transform)
        return self.x[idx], self.y[idx]


#! ==================================================================

# 3. 인스턴스 생성
dataset = MyDataSet(x, y)  # ? __init__(x, y)가 실행된다
print("데이터 수:", len(dataset))  # 5   <- __len__
print("0번 샘플:", dataset[0])  # (tensor([1.]), tensor([0.]))   <- __getitem__

# 4. 데이터로더: __len__으로 개수를 알고, __getitem__으로 하나씩 꺼내 batch로 묶는다
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
print("배치 수:", len(loader))  # 3  (5개 / 2 -> 2, 2, 1)

# 5. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("=== 배치 :", batch_idx, "========")
    print("x:", xb.shape, xb.flatten().tolist())  # (batch, 1)
    print("y:", yb.shape, yb.flatten().tolist())  # ? (batch, 1). x와 같은 2차원


#! 3. 비교: TensorDataset (22_02) ---------------------------------
# 텐서로 바꿔서 넣으면 결과는 똑같다. 꺼낼 때 가공이 필요 없으면 이쪽이 간단하다
t_dataset = TensorDataset(
    torch.tensor(x), torch.tensor(y, dtype=torch.float32).reshape(-1, 1)
)
print("TensorDataset 0번:", t_dataset[0])  # (tensor([1.]), tensor([0.]))
