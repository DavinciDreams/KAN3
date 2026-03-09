"""Simple spline-based Kolmogorov-Arnold Network implementation.

This module provides a compact PyTorch implementation of a KAN layer where
each edge learns a univariate piecewise-linear function over a fixed grid.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence

import torch
from torch import nn


class KANLayer(nn.Module):
    """A KAN layer with one learned univariate function per input-output edge."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        grid_min: float = -1.0,
        grid_max: float = 1.0,
        num_knots: int = 16,
        use_base: bool = True,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        if num_knots < 2:
            raise ValueError("num_knots must be at least 2")
        if grid_max <= grid_min:
            raise ValueError("grid_max must be greater than grid_min")

        self.in_features = in_features
        self.out_features = out_features
        self.grid_min = float(grid_min)
        self.grid_max = float(grid_max)
        self.num_knots = num_knots
        self.use_base = use_base

        grid = torch.linspace(self.grid_min, self.grid_max, steps=num_knots)
        self.register_buffer("grid", grid)

        self.spline_weight = nn.Parameter(
            0.05 * torch.randn(out_features, in_features, num_knots)
        )
        if use_base:
            self.base_scale = nn.Parameter(torch.ones(out_features, in_features))
        else:
            self.register_parameter("base_scale", None)
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected input shape [batch, {self.in_features}], got {tuple(x.shape)}"
            )

        x_clamped = x.clamp(self.grid_min, self.grid_max)
        spacing = (self.grid_max - self.grid_min) / (self.num_knots - 1)
        positions = (x_clamped - self.grid_min) / spacing
        left_idx = positions.floor().long().clamp(0, self.num_knots - 2)
        frac = (positions - left_idx).unsqueeze(1)

        weights = self.spline_weight.unsqueeze(0).expand(x.shape[0], -1, -1, -1)
        left = torch.gather(
            weights,
            dim=3,
            index=left_idx.unsqueeze(1).unsqueeze(-1).expand(-1, self.out_features, -1, 1),
        ).squeeze(-1)
        right = torch.gather(
            weights,
            dim=3,
            index=(left_idx + 1).unsqueeze(1).unsqueeze(-1).expand(-1, self.out_features, -1, 1),
        ).squeeze(-1)

        edge_values = left * (1.0 - frac) + right * frac
        if self.use_base:
            edge_values = edge_values + self.base_scale.unsqueeze(0) * torch.tanh(x).unsqueeze(1)

        return edge_values.sum(dim=2) + self.bias

    def regularization_loss(self) -> torch.Tensor:
        smoothness = (self.spline_weight[..., 1:] - self.spline_weight[..., :-1]).pow(2).mean()
        magnitude = self.spline_weight.pow(2).mean()
        return 0.1 * smoothness + 0.01 * magnitude


class KAN(nn.Module):
    """Stacked Kolmogorov-Arnold Network."""

    def __init__(
        self,
        widths: Sequence[int],
        grid_min: float = -1.0,
        grid_max: float = 1.0,
        num_knots: int = 16,
    ) -> None:
        super().__init__()
        if len(widths) < 2:
            raise ValueError("widths must contain at least input and output sizes")

        self.layers = nn.ModuleList(
            [
                KANLayer(
                    widths[idx],
                    widths[idx + 1],
                    grid_min=grid_min,
                    grid_max=grid_max,
                    num_knots=num_knots,
                )
                for idx in range(len(widths) - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x

    def regularization_loss(self) -> torch.Tensor:
        return sum(layer.regularization_loss() for layer in self.layers)


@dataclass
class TrainingResult:
    model: KAN
    final_loss: float
    prediction_sample: List[float]
    loss_history: List[float]


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def make_demo_data(num_samples: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.linspace(-1.0, 1.0, num_samples).unsqueeze(1)
    y = torch.sin(3.0 * math.pi * x) + 0.3 * x.pow(2)
    return x, y


def train_demo(
    epochs: int = 600,
    learning_rate: float = 1e-2,
    hidden_width: int = 8,
    num_knots: int = 16,
    device: str = "auto",
) -> TrainingResult:
    device = resolve_device(device)

    x, y = make_demo_data()
    x = x.to(device)
    y = y.to(device)

    model = KAN([1, hidden_width, 1], num_knots=num_knots).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    loss_history: List[float] = []

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = loss_fn(prediction, y) + 1e-3 * model.regularization_loss()
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

        if epoch % 200 == 0 or epoch == epochs - 1:
            print(f"epoch={epoch:04d} loss={loss.item():.6f}")

    with torch.no_grad():
        sample_x = torch.tensor([[-1.0], [-0.5], [0.0], [0.5], [1.0]], device=device)
        sample_y = model(sample_x).squeeze(-1).cpu().tolist()
        final_prediction = model(x)
        final_loss = loss_fn(final_prediction, y).item()

    return TrainingResult(
        model=model,
        final_loss=final_loss,
        prediction_sample=sample_y,
        loss_history=loss_history,
    )


def _format_vector(values: Iterable[float]) -> str:
    return "[" + ", ".join(f"{value:.4f}" for value in values) + "]"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a simple Kolmogorov-Arnold Network demo.")
    parser.add_argument("--epochs", type=int, default=600, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate")
    parser.add_argument("--hidden", type=int, default=8, help="Hidden layer width")
    parser.add_argument("--knots", type=int, default=16, help="Number of spline knots per edge")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Torch device: auto, cpu, cuda, or a specific device string",
    )
    args = parser.parse_args()

    result = train_demo(
        epochs=args.epochs,
        learning_rate=args.lr,
        hidden_width=args.hidden,
        num_knots=args.knots,
        device=args.device,
    )
    resolved_device = resolve_device(args.device)
    print(f"device={resolved_device}")
    print(f"final_mse={result.final_loss:.6f}")
    print(f"sample_predictions={_format_vector(result.prediction_sample)}")


if __name__ == "__main__":
    main()
