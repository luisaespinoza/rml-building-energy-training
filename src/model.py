from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    """Small feed-forward network for structured tabular inputs.

    The same class is used for both shared multi-output models and
    target-specific single-output models. Use ``output_dim=2`` for the
    shared HeatingLoad/CoolingLoad surrogate and ``output_dim=1`` for a
    dedicated target net.
    """

    def __init__(self, input_dim: int, hidden_sizes: list[int], output_dim: int = 1):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for hidden in hidden_sizes:
            layers.append(nn.Linear(prev, hidden))
            layers.append(nn.ReLU())
            prev = hidden
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SingleTargetMLP(MLP):
    """MLP specialization for one regression target.

    This class is intentionally thin: it preserves the same hidden-size
    architecture family while making single-target intent explicit in
    checkpoints, scripts, and documentation.
    """

    def __init__(self, input_dim: int, hidden_sizes: list[int]):
        super().__init__(input_dim=input_dim, hidden_sizes=hidden_sizes, output_dim=1)


MODEL_SPECS = {
    "tiny": [32, 16],
    "small": [64, 32],
    "medium": [128, 64, 32],
    "large": [256, 128, 64, 32],
}


def build_model(name: str, input_dim: int, output_dim: int = 1) -> MLP:
    if name not in MODEL_SPECS:
        raise ValueError(f"Unknown model name: {name}. Options: {sorted(MODEL_SPECS)}")
    return MLP(input_dim=input_dim, hidden_sizes=MODEL_SPECS[name], output_dim=output_dim)


def build_single_target_model(name: str, input_dim: int) -> SingleTargetMLP:
    if name not in MODEL_SPECS:
        raise ValueError(f"Unknown model name: {name}. Options: {sorted(MODEL_SPECS)}")
    return SingleTargetMLP(input_dim=input_dim, hidden_sizes=MODEL_SPECS[name])


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))
