import torch
from torch.utils.data import DataLoader, Dataset

# 22_01: 커스텀 Dataset 기본형. 데이터를 클래스 안에 직접 적는다
#   Dataset을 상속하고 __init__, __getitem__, __len__ 3개를 만든다
#   __getitem__(idx)   idx번째 (x, y) 한 쌍을 돌려준다
#   __len__()          데이터 수. DataLoader가 배치 수를 계산할 때 쓴다


# 1. 커스텀 데이터셋 만들기
class MyDataSet(Dataset):
    def __init__(self):
        self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]

        self.y = [0, 1, 0, 1, 0]

    def __getitem__(self, idx):
        # return self.x[idx], self.y[idx]  # 리스트 그대로 -> 배치가 float64 텐서의 리스트
        # ? 텐서로 바꿔서 돌려준다. x는 float32, 분류 정답 y는 long
        return (
            torch.tensor(self.x[idx], dtype=torch.float32),  # [1.0] -> tensor([1.])
            torch.tensor(self.y[idx], dtype=torch.long),  # 0 -> tensor(0)
        )

    def __len__(self):
        return len(self.x)


# 2. 인스턴스 생성

dataset = MyDataSet()

# 3. 데이터로더
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("=== 배치 :", batch_idx, "========")
    print("x:", xb)
    print("y:", yb)
