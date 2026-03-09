"""Train a KAN on the built-in demo signal and save visualizations."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from kolmogorov_arnold_network import KAN, KANLayer, make_demo_data, resolve_device, train_demo


def _ensure_output(path: str) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def save_checkpoint(
    model: KAN,
    output_path: str,
    hidden_width: int,
    num_knots: int,
) -> Path:
    output = _ensure_output(output_path)
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "widths": [1, hidden_width, 1],
            "num_knots": num_knots,
            "state_dict": state_dict,
        },
        output,
    )
    return output


def load_checkpoint(checkpoint_path: str, device: str) -> KAN:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = KAN(checkpoint["widths"], num_knots=checkpoint["num_knots"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model


def save_fit_plot(model: torch.nn.Module, device: str, output_path: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = make_demo_data()
    x = x.to(device)
    with torch.no_grad():
      prediction = model(x).cpu().squeeze(-1)
    x_cpu = x.cpu().squeeze(-1)
    y_cpu = y.squeeze(-1)

    output = _ensure_output(output_path)
    figure, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x_cpu, y_cpu, label="target", linewidth=2.2, color="#275d63")
    ax.plot(x_cpu, prediction, label="KAN", linewidth=2.0, color="#c45a3d")
    ax.set_title("Kolmogorov-Arnold Network Fit")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def save_spline_plot(model: torch.nn.Module, output_path: str) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    first_layer = model.layers[0]
    if not isinstance(first_layer, KANLayer):
        raise TypeError("expected first layer to be a KANLayer")

    output = _ensure_output(output_path)
    figure, axes = plt.subplots(
        first_layer.out_features,
        first_layer.in_features,
        figsize=(4 * first_layer.in_features, 2.4 * first_layer.out_features),
        squeeze=False,
    )
    grid = first_layer.grid.detach().cpu()
    weights = first_layer.spline_weight.detach().cpu()

    for out_idx in range(first_layer.out_features):
        for in_idx in range(first_layer.in_features):
            ax = axes[out_idx][in_idx]
            ax.plot(grid, weights[out_idx, in_idx], color="#c45a3d", linewidth=2.0)
            ax.set_title(f"edge x{in_idx} -> h{out_idx}")
            ax.grid(alpha=0.2)

    figure.suptitle("Learned First-Layer Spline Functions", y=1.01)
    figure.tight_layout()
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a trained KAN.")
    parser.add_argument("--epochs", type=int, default=400, help="Training epochs")
    parser.add_argument("--hidden", type=int, default=8, help="Hidden width")
    parser.add_argument("--knots", type=int, default=16, help="Spline knots")
    parser.add_argument("--lr", type=float, default=1e-2, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Torch device")
    parser.add_argument(
        "--fit-plot",
        type=str,
        default="outputs/kan_fit.png",
        help="Output path for function fit plot",
    )
    parser.add_argument(
        "--spline-plot",
        type=str,
        default="outputs/kan_splines.png",
        help="Output path for learned spline plot",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/kan_demo.pt",
        help="Checkpoint output path",
    )
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        help="Load an existing checkpoint instead of training",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    if args.load_checkpoint:
        model = load_checkpoint(args.load_checkpoint, device)
        final_mse = float("nan")
        checkpoint_path = Path(args.load_checkpoint)
    else:
        result = train_demo(
            epochs=args.epochs,
            learning_rate=args.lr,
            hidden_width=args.hidden,
            num_knots=args.knots,
            device=device,
        )
        model = result.model
        final_mse = result.final_loss
        checkpoint_path = save_checkpoint(model, args.checkpoint, args.hidden, args.knots)

    fit_plot = save_fit_plot(model, device, args.fit_plot)
    spline_plot = save_spline_plot(model.cpu(), args.spline_plot)

    print(f"device={device}")
    if not math.isnan(final_mse):
        print(f"final_mse={final_mse:.6f}")
    print(f"checkpoint={checkpoint_path}")
    print(f"fit_plot={fit_plot}")
    print(f"spline_plot={spline_plot}")


if __name__ == "__main__":
    main()
