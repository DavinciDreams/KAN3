"""Kuramoto oscillator network simulation.

This module provides a small, dependency-light implementation of a Kuramoto
oscillator network with weighted coupling, Euler and RK4 integration, and a
simple command-line demo.
"""

from __future__ import annotations

import argparse
import cmath
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional, Sequence


def _validate_square_matrix(matrix: Sequence[Sequence[float]], size: int) -> None:
    if len(matrix) != size:
        raise ValueError(f"adjacency must have {size} rows, got {len(matrix)}")
    for row in matrix:
        if len(row) != size:
            raise ValueError("adjacency must be square")


def _build_all_to_all(size: int, weight: float = 1.0) -> List[List[float]]:
    adjacency = []
    for i in range(size):
        row = []
        for j in range(size):
            row.append(0.0 if i == j else weight)
        adjacency.append(row)
    return adjacency


@dataclass
class KuramotoNetwork:
    """Simulates a network of coupled Kuramoto phase oscillators."""

    natural_frequencies: Sequence[float]
    coupling: float = 1.0
    adjacency: Optional[Sequence[Sequence[float]]] = None
    phases: Optional[Sequence[float]] = None
    rng_seed: Optional[int] = None
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.natural_frequencies = list(self.natural_frequencies)
        self.size = len(self.natural_frequencies)
        if self.size == 0:
            raise ValueError("natural_frequencies must not be empty")

        self._rng = random.Random(self.rng_seed)

        if self.adjacency is None:
            self.adjacency = _build_all_to_all(self.size)
        else:
            self.adjacency = [list(row) for row in self.adjacency]
            _validate_square_matrix(self.adjacency, self.size)

        if self.phases is None:
            self.phases = [
                self._rng.uniform(0.0, 2.0 * math.pi) for _ in range(self.size)
            ]
        else:
            if len(self.phases) != self.size:
                raise ValueError("phases and natural_frequencies must have the same length")
            self.phases = [self._wrap_phase(value) for value in self.phases]

    @staticmethod
    def _wrap_phase(theta: float) -> float:
        return theta % (2.0 * math.pi)

    def phase_derivatives(self, phases: Optional[Sequence[float]] = None) -> List[float]:
        current = self.phases if phases is None else list(phases)
        derivatives: List[float] = []

        for i in range(self.size):
            interaction = 0.0
            for j in range(self.size):
                weight = self.adjacency[i][j]
                if weight:
                    interaction += weight * math.sin(current[j] - current[i])
            derivatives.append(self.natural_frequencies[i] + self.coupling * interaction)

        return derivatives

    def step(self, dt: float, method: str = "rk4") -> List[float]:
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        method = method.lower()
        current = list(self.phases)

        if method == "euler":
            k1 = self.phase_derivatives(current)
            updated = [theta + dt * delta for theta, delta in zip(current, k1)]
        elif method == "rk4":
            k1 = self.phase_derivatives(current)
            p2 = [theta + 0.5 * dt * delta for theta, delta in zip(current, k1)]
            k2 = self.phase_derivatives(p2)
            p3 = [theta + 0.5 * dt * delta for theta, delta in zip(current, k2)]
            k3 = self.phase_derivatives(p3)
            p4 = [theta + dt * delta for theta, delta in zip(current, k3)]
            k4 = self.phase_derivatives(p4)
            updated = [
                theta + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d)
                for theta, a, b, c, d in zip(current, k1, k2, k3, k4)
            ]
        else:
            raise ValueError("method must be 'euler' or 'rk4'")

        self.phases = [self._wrap_phase(theta) for theta in updated]
        return list(self.phases)

    def order_parameter(self, phases: Optional[Sequence[float]] = None) -> complex:
        current = self.phases if phases is None else phases
        total = sum(cmath.exp(1j * theta) for theta in current)
        return total / self.size

    def coherence(self, phases: Optional[Sequence[float]] = None) -> float:
        return abs(self.order_parameter(phases))

    def mean_phase(self, phases: Optional[Sequence[float]] = None) -> float:
        return cmath.phase(self.order_parameter(phases))

    def simulate(
        self,
        duration: float,
        dt: float,
        method: str = "rk4",
        sample_every: int = 1,
    ) -> List[dict]:
        if duration <= 0.0:
            raise ValueError("duration must be positive")
        if sample_every <= 0:
            raise ValueError("sample_every must be positive")

        steps = int(duration / dt)
        if steps <= 0:
            raise ValueError("duration / dt must be at least 1")

        history: List[dict] = [
            {
                "time": 0.0,
                "phases": list(self.phases),
                "coherence": self.coherence(),
                "mean_phase": self.mean_phase(),
            }
        ]

        for step_idx in range(1, steps + 1):
            self.step(dt, method=method)
            if step_idx % sample_every == 0 or step_idx == steps:
                history.append(
                    {
                        "time": step_idx * dt,
                        "phases": list(self.phases),
                        "coherence": self.coherence(),
                        "mean_phase": self.mean_phase(),
                    }
                )

        return history


def gaussian_frequencies(
    size: int,
    mean: float = 0.0,
    stddev: float = 1.0,
    seed: Optional[int] = None,
) -> List[float]:
    if size <= 0:
        raise ValueError("size must be positive")
    rng = random.Random(seed)
    return [rng.gauss(mean, stddev) for _ in range(size)]


def ring_adjacency(size: int, weight: float = 1.0) -> List[List[float]]:
    if size <= 1:
        raise ValueError("size must be greater than 1")
    adjacency = [[0.0 for _ in range(size)] for _ in range(size)]
    for i in range(size):
        adjacency[i][(i - 1) % size] = weight
        adjacency[i][(i + 1) % size] = weight
    return adjacency


def _format_vector(values: Iterable[float], precision: int = 3) -> str:
    return "[" + ", ".join(f"{value:.{precision}f}" for value in values) + "]"


def plot_history(history: Sequence[dict], output_path: str) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required for plotting") from exc

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    times = [entry["time"] for entry in history]
    coherences = [entry["coherence"] for entry in history]
    phase_series = list(zip(*(entry["phases"] for entry in history)))

    figure, (ax_phase, ax_coherence) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    for index, oscillator_phases in enumerate(phase_series):
        ax_phase.plot(times, oscillator_phases, linewidth=1.2, label=f"osc {index}")

    ax_phase.set_ylabel("Phase (rad)")
    ax_phase.set_title("Kuramoto oscillator phases")
    ax_phase.set_ylim(0.0, 2.0 * math.pi)
    ax_phase.set_yticks([0.0, math.pi, 2.0 * math.pi])
    ax_phase.set_yticklabels(["0", "pi", "2pi"])
    if len(phase_series) <= 12:
        ax_phase.legend(ncol=3, fontsize=8, frameon=False)

    ax_coherence.plot(times, coherences, color="#c44536", linewidth=2.0)
    ax_coherence.set_xlabel("Time")
    ax_coherence.set_ylabel("Coherence")
    ax_coherence.set_ylim(0.0, 1.05)
    ax_coherence.set_title("Synchronization order parameter")
    ax_coherence.grid(alpha=0.25)

    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def animate_history(history: Sequence[dict], output_path: str, fps: int = 20) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.animation as animation
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("matplotlib and numpy are required for animation") from exc

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    figure, (ax_circle, ax_coherence) = plt.subplots(
        1, 2, figsize=(10, 5), gridspec_kw={"width_ratios": [1.0, 1.2]}
    )

    theta = np.linspace(0.0, 2.0 * math.pi, 400)
    ax_circle.plot(np.cos(theta), np.sin(theta), color="#d9d9d9", linewidth=1.2)
    scatter = ax_circle.scatter([], [], s=55, color="#1f77b4")
    mean_vector, = ax_circle.plot([], [], color="#c44536", linewidth=2.0)
    title = ax_circle.set_title("t = 0.00")
    ax_circle.set_aspect("equal", adjustable="box")
    ax_circle.set_xlim(-1.2, 1.2)
    ax_circle.set_ylim(-1.2, 1.2)
    ax_circle.set_xticks([])
    ax_circle.set_yticks([])

    times = [entry["time"] for entry in history]
    coherences = [entry["coherence"] for entry in history]
    coherence_line, = ax_coherence.plot([], [], color="#c44536", linewidth=2.0)
    coherence_marker, = ax_coherence.plot([], [], "o", color="#1f77b4")
    ax_coherence.set_xlim(min(times), max(times) if max(times) > 0 else 1.0)
    ax_coherence.set_ylim(0.0, 1.05)
    ax_coherence.set_xlabel("Time")
    ax_coherence.set_ylabel("Coherence")
    ax_coherence.set_title("Synchronization")
    ax_coherence.grid(alpha=0.25)

    def update(frame_index: int):
        entry = history[frame_index]
        phases = np.array(entry["phases"])
        points = np.column_stack((np.cos(phases), np.sin(phases)))
        scatter.set_offsets(points)

        mean_phase = entry["mean_phase"]
        coherence = entry["coherence"]
        mean_vector.set_data(
            [0.0, coherence * math.cos(mean_phase)],
            [0.0, coherence * math.sin(mean_phase)],
        )

        coherence_line.set_data(times[: frame_index + 1], coherences[: frame_index + 1])
        coherence_marker.set_data([entry["time"]], [coherence])
        title.set_text(f"t = {entry['time']:.2f}")
        return scatter, mean_vector, coherence_line, coherence_marker, title

    anim = animation.FuncAnimation(
        figure,
        update,
        frames=len(history),
        interval=max(1, int(1000 / max(1, fps))),
        blit=True,
    )

    suffix = output.suffix.lower()
    if suffix == ".gif":
        writer = animation.PillowWriter(fps=fps)
    else:
        writer = animation.FFMpegWriter(fps=fps)

    anim.save(output, writer=writer)
    plt.close(figure)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Kuramoto oscillator network demo.")
    parser.add_argument("--n", type=int, default=8, help="Number of oscillators")
    parser.add_argument("--coupling", type=float, default=0.6, help="Global coupling strength")
    parser.add_argument("--duration", type=float, default=10.0, help="Simulation time")
    parser.add_argument("--dt", type=float, default=0.02, help="Time step")
    parser.add_argument(
        "--topology",
        choices=("all-to-all", "ring"),
        default="all-to-all",
        help="Network topology",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument(
        "--method",
        choices=("euler", "rk4"),
        default="rk4",
        help="Integration method",
    )
    parser.add_argument(
        "--sample-every",
        type=int,
        default=10,
        help="Store every N integration steps in the simulation history",
    )
    parser.add_argument(
        "--plot",
        type=str,
        help="Write a static PNG summary plot to this path",
    )
    parser.add_argument(
        "--animate",
        type=str,
        help="Write an animation to this path (.gif recommended, .mp4 requires ffmpeg)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Frames per second for animation output",
    )
    args = parser.parse_args()

    frequencies = gaussian_frequencies(args.n, stddev=0.4, seed=args.seed)
    adjacency = None if args.topology == "all-to-all" else ring_adjacency(args.n)

    network = KuramotoNetwork(
        natural_frequencies=frequencies,
        coupling=args.coupling,
        adjacency=adjacency,
        rng_seed=args.seed,
    )
    history = network.simulate(
        args.duration,
        args.dt,
        method=args.method,
        sample_every=args.sample_every,
    )

    initial = history[0]
    final = history[-1]

    print("Kuramoto oscillator network")
    print(f"oscillators: {args.n}")
    print(f"topology: {args.topology}")
    print(f"coupling: {args.coupling}")
    print(f"duration: {args.duration}")
    print(f"dt: {args.dt}")
    print(f"method: {args.method}")
    print(f"natural frequencies: {_format_vector(frequencies)}")
    print(f"initial coherence: {initial['coherence']:.3f}")
    print(f"final coherence: {final['coherence']:.3f}")
    print(f"final phases: {_format_vector(final['phases'])}")

    if args.plot:
        plot_path = plot_history(history, args.plot)
        print(f"plot written to: {plot_path}")

    if args.animate:
        animation_path = animate_history(history, args.animate, fps=args.fps)
        print(f"animation written to: {animation_path}")


if __name__ == "__main__":
    main()
