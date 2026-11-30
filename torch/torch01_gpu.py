"""
torch01. GPU 사용 환경 확인

[학습 목표]
- PyTorch가 GPU를 인식하는지 확인한다.
- 설치된 torch, CUDA, cuDNN 버전을 확인한다.

[핵심 정리]
1. CUDA: NVIDIA GPU에서 연산을 돌리기 위한 플랫폼.
2. cuDNN: CUDA 위에서 딥러닝 연산(합성곱 등)을 빠르게 해주는 라이브러리.
3. GPU 번호는 0부터 센다. 1개면 ID는 0이다.
4. torch.cuda.is_available()이 True여야 .cuda()를 쓸 수 있다.
"""

import torch

# 버전의 +cu132는 CUDA 13.2용으로 빌드된 torch라는 뜻
print("torch 버전: ", torch.__version__)

# 지금 환경에서 GPU를 쓸 수 있으면 True
cuda_available = torch.cuda.is_available()

print("CUDA 사용 가능 여부:", cuda_available)

# PyTorch가 인식한 GPU 개수 (없으면 0)
gpu_count = torch.cuda.device_count()


print("사용 가능 GPU 갯수: ", gpu_count)

if cuda_available:
    # ! 함수는 ()를 붙여야 호출된다.
    #   current_device 라고만 쓰면 번호가 아니라 함수 자체가 담겨서
    #   get_device_name()에 넘길 때 타입 에러가 난다.
    device = torch.cuda.current_device()
    print("현재 사용중인 GPU 장치 ID: ", device)
    print("현재 GPU 이름: ", torch.cuda.get_device_name(device))
else:
    print("GPU 없음")

# torch가 빌드된 CUDA 버전.
# nvidia-smi에 나오는 CUDA 버전(드라이버가 지원하는 버전)과는 다를 수 있다.
print("CUDA 버전: ", torch.version.cuda)

cudnn_version = torch.backends.cudnn.version()

# 92600처럼 정수로 나온다. cuDNN을 쓸 수 없으면 None
if cudnn_version is not None:
    print("cuDNN 버전: ", cudnn_version)
else:
    print("cuDNN 없다")

"""
? torch 버전:  2.15.0+cu132
? CUDA 사용 가능 여부: True
? 사용 가능 GPU 갯수:  1
? 현재 사용중인 GPU 장치 ID:  0
? 현재 GPU 이름:  NVIDIA GeForce RTX 4060 Laptop GPU
? CUDA 버전:  13.2
? cuDNN 버전:  92600
"""
