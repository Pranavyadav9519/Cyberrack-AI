import torch
import torch.nn as nn


class AO1JCHDBCModel(nn.Module):
    """Simple MLP classifier used for the `ao1jchdbc` example."""

    def __init__(self, input_dim: int, hidden: int = 64, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(input_dim: int, num_classes: int, hidden: int = 64) -> AO1JCHDBCModel:
    return AO1JCHDBCModel(input_dim=input_dim, hidden=hidden, num_classes=num_classes)
