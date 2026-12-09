"""
torch14_class_01. 클래스 모델: 캘리포니아 집값 회귀

[실무형에서 달라지는 점]
1. 바꿔 가며 실험할 값은 Config 한 곳에 모은다. (층 크기, 활성화 함수, lr, epoch)
2. 모델은 전역 변수를 읽지 않고 생성자 인자로 받는다. -> 다른 데이터에도 재사용
3. 데이터 준비, 훈련, 평가를 함수로 나누고 main()에서 순서대로 부른다.
4. if __name__ == "__main__": 다른 파일에서 import하면 훈련이 실행되지 않는다.

[실험하는 법]
Config의 값만 바꾼다. 모델, 훈련 코드는 고치지 않는다.
    hidden_dims=(64, 32), activations=(nn.ReLU, nn.ReLU)

[실행 결과] (기본 Config, torch11_regression_01과 같은 구조)
     test loss 0.9412   r2 0.2829
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


#! 0. 설정 --------------------------------------------------------
@dataclass(frozen=True)  # frozen: 실행 중에 값이 바뀌지 않게 한다
class Config:
    hidden_dims: tuple[int, ...] = (5, 2)  # 은닉층 크기
    # 괄호 없이 "클래스"를 담는다. 만드는 것은 모델 안에서 한다
    activations: tuple[type[nn.Module], ...] = (nn.ReLU, nn.LeakyReLU)
    lr: float = 0.01
    epochs: int = 100
    test_size: float = 0.3
    seed: int = 42
    log_every: int = 10  # 몇 epoch마다 출력할지


#! 1. 데이터 ------------------------------------------------------
def load_data(config: Config, device: torch.device):
    """x_train, x_test, y_train, y_test 텐서를 돌려준다."""
    x, y = fetch_california_housing(return_X_y=True)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=config.test_size, random_state=config.seed
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)  # train 기준
    x_test = scaler.transform(x_test)

    def to_tensor(array):
        return torch.tensor(array, dtype=torch.float32, device=device)

    return (
        to_tensor(x_train),
        to_tensor(x_test),
        to_tensor(y_train).unsqueeze(1),
        to_tensor(y_test).unsqueeze(1),
    )


#! 2. 모델 구성 ---------------------------------------------------
#! ==================================================================
#! ★ [핵심] 설정값으로 층을 쌓는 클래스
#! ==================================================================
class Model(nn.Module):
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: tuple[int, ...],
        activations: tuple[type[nn.Module], ...],
    ):
        super().__init__()

        layers = []
        in_dim = input_dim  # 다음 층의 입력 크기를 기억한다
        # strict=True: 두 개수가 다르면 에러를 낸다
        for hidden_dim, activation in zip(hidden_dims, activations, strict=True):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation())  # 여기서 객체를 만든다
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, output_dim))  # 출력층: 회귀라 활성화 없음
        self.net = nn.Sequential(*layers)  # *: 리스트를 풀어서 넣는다

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


#! ==================================================================
#! ★ [핵심] 설정값으로 층을 쌓는 클래스
#! ==================================================================


#! 3. 훈련, 평가 --------------------------------------------------
def train_one_epoch(model, criterion, optimizer, x, y) -> float:
    model.train()
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()  # 함수 전체에서 기울기 기록을 끈다 (with 블록과 같은 효과)
def evaluate(model, criterion, x, y) -> tuple[float, float]:
    model.eval()
    y_pred = model(x)
    loss = criterion(y_pred, y).item()
    r2 = r2_score(y.cpu().numpy(), y_pred.cpu().numpy())
    return loss, r2


#! 4. 실행 --------------------------------------------------------
def main(config: Config):
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print(config)  # 어떤 설정으로 돌렸는지 기록으로 남긴다

    x_train, x_test, y_train, y_test = load_data(config, device)

    model = Model(
        input_dim=x_train.shape[1],  # 8. 데이터에서 읽는다
        output_dim=y_train.shape[1],  # 1
        hidden_dims=config.hidden_dims,
        activations=config.activations,
    ).to(device)
    print(model)  # 층 구성 확인

    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=config.lr)

    for epoch in range(1, config.epochs + 1):
        loss = train_one_epoch(model, criterion, optimizer, x_train, y_train)
        if epoch % config.log_every == 0:
            print(f"epoch: {epoch:4d}/{config.epochs}, loss: {loss:.6f}")

    test_loss, r2 = evaluate(model, criterion, x_test, y_test)
    print(f"test loss: {test_loss:.4f}   r2: {r2:.4f}")


if __name__ == "__main__":
    main(Config())
