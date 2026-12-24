import torch
from torch.utils.data import DataLoader, TensorDataset

# 22_02: TensorDataset. 텐서 x, y만 넣으면 22_01의 클래스를 대신해 준다
#   TensorDataset(x, y)[idx] -> (x[idx], y[idx])
#   x, y는 텐서여야 하고 개수(첫 번째 차원)가 같아야 한다

# # 1. 커스텀 데이터셋 만들기 (22_01 방식. TensorDataset 한 줄로 대신한다)
# class MyDataSet(Dataset):
#     def __init__(self):
#         self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
#         self.y = [0, 1, 0, 1, 0]

#     def __getitem__(self, idx):
#         return self.x[idx], self.y[idx]

#     def __len__(self):
#         return len(self.x)

x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])
y = torch.tensor([0, 1, 0, 1, 0])

# 2. 인스턴스 생성
dataset = TensorDataset(x, y)

# 3. 데이터로더
loader = DataLoader(dataset, batch_size=2, shuffle=True)

# 4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("=== 배치 :", batch_idx, "========")
    print("x:", xb)
    print("y:", yb)
