"""
torch02. 텐서를 GPU에 올려서 더하기

[학습 목표]
- 텐서를 만들고 GPU로 옮긴다.
- 연산 결과가 어느 장치에 생기는지 확인한다.

[핵심 정리]
1. 텐서(tensor): PyTorch의 기본 데이터 단위. 차원 수에 따라 부르는 이름이 다르다.
     0차원 = 스칼라(scalar)   torch.tensor(1.0)
     1차원 = 벡터(vector)     torch.tensor([1.0, 2.0])
     2차원 = 행렬(matrix)     torch.tensor([[1.0, 2.0], [3.0, 4.0]])
     3차원 이상 = 텐서
2. 장치(device): 텐서는 CPU 메모리나 GPU 메모리 중 한 곳에 있다.
     따로 지정하지 않으면 CPU에 만들어진다.
3. 연산하는 텐서들은 같은 장치에 있어야 한다.
     결과도 그 장치에 생긴다.
"""

import torch

# ? vector: 1차원 텐서, shape은 (3,)
#   1.0처럼 소수점을 찍으면 float32, [1, 2, 3]으로 쓰면 int64가 된다.
#   .cuda()는 CPU에 만든 텐서를 GPU로 "복사"한 새 텐서를 돌려준다. (원본은 그대로)
a = torch.tensor([1.0, 2.0, 3.0]).cuda()
b = torch.tensor([4.0, 5.0, 6.0]).cuda()

c = a + b

# GPU에 있는 텐서를 출력하면 device='cuda:0'이 같이 표시된다.
print(a)  # tensor([1., 2., 3.], device='cuda:0')
print(b)  # tensor([4., 5., 6.], device='cuda:0')
print(c)  # tensor([5., 7., 9.], device='cuda:0')

# ? default cpu
#   기본값이 cpu인 것은 맞지만, a와 b가 GPU에 있으므로 c도 GPU에 생긴다.
print(c.device)  # cuda:0  (0은 첫 번째 GPU 번호)


# [참고]
# 1) 장치가 섞이면 에러
#      torch.tensor([1.0, 2.0, 3.0]) + a
#      -> RuntimeError: Expected all tensors to be on the same device ...
#
# 2) GPU가 없는 PC에서도 돌아가게 쓰는 방법
#      device = "cuda" if torch.cuda.is_available() else "cpu"
#      a = torch.tensor([1.0, 2.0, 3.0], device=device)  # 처음부터 그 장치에 생성
#
# 3) NumPy로 바꾸려면 먼저 CPU로 가져와야 한다
#      c.cpu().numpy()
