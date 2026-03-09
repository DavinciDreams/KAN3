"""Train a KAN to predict Kuramoto synchronization outcomes."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
from torch import nn

from kolmogorov_arnold_network import KAN, resolve_device
from kuramoto_network import KuramotoNetwork, gaussian_frequencies, ring_adjacency


def _normalize_feature(value: float, min_value: float, max_value: float) -> float:
    return 2.0 * ((value - min_value) / (max_value - min_value)) - 1.0


def build_kuramoto_dataset(
    num_samples: int = 320,
    oscillators: int = 12,
    duration: float = 6.0,
    dt: float = 0.04,
) -> Tuple[torch.Tensor, torch.Tensor]:
    features = []
    targets = []

    for sample_idx in range(num_samples):
        topology_flag = sample_idx % 2
        topology = "ring" if topology_flag else "all"
        coupling = 0.05 + 2.2 * ((sample_idx * 37) % 100) / 99.0
        spread = 0.08 + 1.12 * ((sample_idx * 19) % 100) / 99.0
        seed = 1000 + sample_idx

        frequencies = gaussian_frequencies(oscillators, stddev=spread, seed=seed)
        adjacency = None if topology == "all" else ring_adjacency(oscillators)
        network = KuramotoNetwork(
            natural_frequencies=frequencies,
            coupling=coupling,
            adjacency=adjacency,
            rng_seed=seed,
        )
        initial_coherence = network.coherence()
        history = network.simulate(duration=duration, dt=dt, sample_every=max(1, int(0.4 / dt)))
        final_coherence = history[-1]["coherence"]

        features.append(
            [
                _normalize_feature(coupling, 0.05, 2.25),
                _normalize_feature(spread, 0.08, 1.20),
                -1.0 if topology == "all" else 1.0,
                _normalize_feature(initial_coherence, 0.0, 1.0),
            ]
        )
        targets.append([2.0 * final_coherence - 1.0])

    return torch.tensor(features, dtype=torch.float32), torch.tensor(targets, dtype=torch.float32)


def save_checkpoint(
    model: KAN,
    output_path: str,
    hidden_width: int,
    num_knots: int,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(
        {
            "widths": [4, hidden_width, 1],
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


def train_kuramoto_kan(
    epochs: int = 500,
    hidden_width: int = 12,
    num_knots: int = 18,
    learning_rate: float = 8e-3,
    device: str = "auto",
) -> tuple[KAN, list[float], torch.Tensor, torch.Tensor]:
    device = resolve_device(device)
    x, y = build_kuramoto_dataset()
    split = int(0.8 * x.shape[0])
    x_train, x_test = x[:split].to(device), x[split:].to(device)
    y_train, y_test = y[:split].to(device), y[split:].to(device)

    model = KAN([x.shape[1], hidden_width, 1], num_knots=num_knots).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()
    history: list[float] = []

    for epoch in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x_train)
        loss = loss_fn(prediction, y_train) + 1e-3 * model.regularization_loss()
        loss.backward()
        optimizer.step()
        history.append(loss.item())

        if epoch % 100 == 0 or epoch == epochs - 1:
            with torch.no_grad():
                val_loss = loss_fn(model(x_test), y_test).item()
            print(f"epoch={epoch:04d} train_loss={loss.item():.6f} val_loss={val_loss:.6f}")

    return model, history, x_test.cpu(), y_test.cpu()


def save_kuramoto_fit_plot(
    model: KAN,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    output_path: str,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = model.cpu()
    with torch.no_grad():
        prediction = model(x_test).squeeze(-1)

    truth = 0.5 * (y_test.squeeze(-1) + 1.0)
    pred = 0.5 * (prediction + 1.0)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(truth, pred, s=24, alpha=0.8, color="#275d63")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#c44536")
    axes[0].set_title("Predicted vs Actual Final Coherence")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")
    axes[0].grid(alpha=0.2)

    residual = pred - truth
    axes[1].hist(residual.numpy(), bins=20, color="#c45a3d", alpha=0.85)
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Prediction Error")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.2)

    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def save_kuramoto_prediction_map(
    model: KAN,
    output_path: str,
    topology: str = "all",
    initial_coherence: float = 0.35,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    model = model.cpu()
    couplings = np.linspace(0.05, 2.25, 60)
    spreads = np.linspace(0.08, 1.20, 50)
    grid = np.zeros((len(spreads), len(couplings)), dtype=float)
    topology_value = -1.0 if topology == "all" else 1.0
    initial_value = _normalize_feature(initial_coherence, 0.0, 1.0)

    rows = []
    for spread in spreads:
        for coupling in couplings:
            rows.append(
                [
                    _normalize_feature(coupling, 0.05, 2.25),
                    _normalize_feature(spread, 0.08, 1.20),
                    topology_value,
                    initial_value,
                ]
            )

    with torch.no_grad():
        prediction = model(torch.tensor(rows, dtype=torch.float32)).squeeze(-1)
    prediction = (0.5 * (prediction.numpy() + 1.0)).reshape(len(spreads), len(couplings))
    grid[:, :] = prediction

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, ax = plt.subplots(figsize=(9.5, 5.5))
    image = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=[couplings.min(), couplings.max(), spreads.min(), spreads.max()],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    ax.set_title(f"KAN-Predicted Kuramoto Coherence ({topology})")
    ax.set_xlabel("Coupling")
    ax.set_ylabel("Frequency spread")
    colorbar = figure.colorbar(image, ax=ax)
    colorbar.set_label("Predicted final coherence")
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a KAN on Kuramoto simulation data.")
    parser.add_argument("--epochs", type=int, default=500, help="Training epochs")
    parser.add_argument("--hidden", type=int, default=12, help="Hidden width")
    parser.add_argument("--knots", type=int, default=18, help="Spline knots")
    parser.add_argument("--lr", type=float, default=8e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Torch device")
    parser.add_argument(
        "--plot",
        type=str,
        default="outputs/kuramoto_kan_fit.png",
        help="Output path for evaluation plot",
    )
    parser.add_argument(
        "--map-plot",
        type=str,
        default="outputs/kuramoto_kan_map.png",
        help="Output path for 2D prediction map",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/kuramoto_kan.pt",
        help="Checkpoint output path",
    )
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        help="Load an existing checkpoint instead of training",
    )
    parser.add_argument(
        "--map-topology",
        choices=("all", "ring"),
        default="all",
        help="Topology used for the prediction map",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    if args.load_checkpoint:
        model = load_checkpoint(args.load_checkpoint, device)
        x_test, y_test = build_kuramoto_dataset()
        split = int(0.8 * x_test.shape[0])
        x_test, y_test = x_test[split:], y_test[split:]
        checkpoint_path = Path(args.load_checkpoint)
    else:
        model, _, x_test, y_test = train_kuramoto_kan(
            epochs=args.epochs,
            hidden_width=args.hidden,
            num_knots=args.knots,
            learning_rate=args.lr,
            device=device,
        )
        checkpoint_path = save_checkpoint(model, args.checkpoint, args.hidden, args.knots)
    plot_path = save_kuramoto_fit_plot(model, x_test, y_test, args.plot)
    map_plot_path = save_kuramoto_prediction_map(model, args.map_plot, topology=args.map_topology)
    with torch.no_grad():
        final_mse = nn.MSELoss()(model.cpu()(x_test), y_test).item()

    print(f"device={device}")
    print(f"test_mse={final_mse:.6f}")
    print(f"checkpoint={checkpoint_path}")
    print(f"plot={plot_path}")
    print(f"map_plot={map_plot_path}")


if __name__ == "__main__":
    main()
