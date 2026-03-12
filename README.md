# Kuramoto Oscillator Network

Small standalone Python implementation of a Kuramoto phase oscillator network.

## Kolmogorov-Arnold Network

There is also a compact spline-based KAN implementation in
`kolmogorov_arnold_network.py`.

Run the demo:

```bash
python3 kolmogorov_arnold_network.py
```

The script will automatically use CUDA when PyTorch can see a GPU. To force GPU:

```bash
python3 kolmogorov_arnold_network.py --device cuda
```

Example options:

```bash
python3 kolmogorov_arnold_network.py --epochs 800 --hidden 12 --knots 20
```

Use it as a module:

```python
from kolmogorov_arnold_network import KAN

model = KAN([2, 8, 1], num_knots=16)
```

## KAN Visualizer

Train the demo KAN and save fit + spline plots:

```bash
python3 kan_visualizer.py
```

This writes:

```bash
outputs/kan_fit.png
outputs/kan_splines.png
```

It also saves a checkpoint by default:

```bash
outputs/kan_demo.pt
```

Reload that checkpoint without retraining:

```bash
python3 kan_visualizer.py --load-checkpoint outputs/kan_demo.pt
```

## KAN on Kuramoto Data

Train a KAN to predict final Kuramoto coherence from simulation parameters and
initial state:

```bash
python3 kuramoto_kan_experiment.py
```

This writes:

```bash
outputs/kuramoto_kan_fit.png
outputs/kuramoto_kan_map.png
outputs/kuramoto_kan.pt
```

Reload the saved model without retraining:

```bash
python3 kuramoto_kan_experiment.py --load-checkpoint outputs/kuramoto_kan.pt
```

## Artifact Viewer

Generate a manifest for the browser viewer:

```bash
python3 generate_artifact_manifest.py
```

Then, with the local file server running, open:

```text
http://localhost:8000/artifact_viewer.html
```

## Kuramoto Token KAN Lab

Open the browser lab for training a client-side KAN directly on Kuramoto
oscillator tokens:

```text
http://localhost:8000/kuramoto_token_kan_lab.html
```

The page can also export and import its browser-side KAN weights as JSON
checkpoints, and it can load external JSON token sequences and reinterpret them
as Kuramoto oscillator states for training. It also supports direct token paste
and common payloads such as `{"input_ids":[...]}`. A format preset dropdown and
live token-to-oscillator preview are included in the page. Attention masks and
per-token embedding vectors are also supported, along with a side-by-side raw /
masked / embedding projection comparison view.

## Multichannel Oscillator Lab

Open the intermediate browser lab for multi-channel oscillator tokens with
linear-time mean-field coupling:

```text
http://localhost:8000/multichannel_oscillator_lab.html
```

## Oscillator Model Benchmark

Open the side-by-side benchmark page for scalar Kuramoto, token-KAN, and
multichannel oscillator variants:

```text
http://localhost:8000/oscillator_model_benchmark.html
```

## Interactive visualizer

Start a local file server:

```bash
cd /home/ubuntu/KAN3
python3 -m http.server 8000
```

Then open `http://localhost:8000/interactive_visualizer.html`.

The visualizer is fully client-side, so there is no backend dependency beyond serving the file.

## Run the demo

```bash
python3 kuramoto_network.py
```

Example options:

```bash
python3 kuramoto_network.py --n 16 --coupling 1.2 --topology ring --duration 20
```

## Visualize a run

Write a static plot:

```bash
python3 kuramoto_network.py --plot outputs/kuramoto.png
```

Write an animated GIF:

```bash
python3 kuramoto_network.py --animate outputs/kuramoto.gif
```

`--animate demo.mp4` also works if `ffmpeg` is installed.

## Use as a module

```python
from kuramoto_network import (
    KuramotoNetwork,
    gaussian_frequencies,
    plot_history,
    ring_adjacency,
)

frequencies = gaussian_frequencies(10, stddev=0.3, seed=1)
network = KuramotoNetwork(
    natural_frequencies=frequencies,
    coupling=0.8,
    adjacency=ring_adjacency(10),
    rng_seed=1,
)

history = network.simulate(duration=5.0, dt=0.01)
print(history[-1]["coherence"])
plot_history(history, "outputs/run.png")
```
