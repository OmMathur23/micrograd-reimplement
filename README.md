# micrograd-reimplement

A from-scratch implementation of an automatic differentiation engine and neural network library, built while following Andrej Karpathy's *micrograd* and *Neural Networks: Zero to Hero* series.

## Overview

This project implements reverse-mode automatic differentiation (backpropagation) from first principles, without relying on any deep learning framework. On top of the autograd engine, a small neural network library (neurons, layers, MLPs) is built, trained, and visualized.

## Components

- **`engine.py`** — Core autograd engine. Implements the `Value` class, which wraps scalars and tracks their computational graph, supporting automatic backpropagation via `.backward()`.
- **`neuralnet.py`** — Neural network library built on top of the autograd engine: `Neuron`, `Layer`, and `MLP` classes, composed entirely from `Value` operations.
- **`draw_dot.py`** — Utility to visualize a `Value`'s computational graph using Graphviz, rendering forward values and gradients at each node.
- **`draw_nn.py`** — Custom visualization module for rendering the structure of a trained neural network (extension beyond the base tutorial).
- **`test.py`** — Test/verification script, including gradient checks against PyTorch to confirm the autograd engine's correctness.

## How It Works

Every operation (addition, multiplication, tanh, etc.) on a `Value` object records itself in a computational graph. Calling `.backward()` on the final output triggers a reverse topological traversal of this graph, applying the chain rule at each node to compute gradients — the same mechanism (at a small scale) that powers PyTorch and other deep learning frameworks under the hood.

## Requirements

- Python 3.x
- Graphviz (for visualization via `draw_dot.py` / `draw_nn.py`)

```bash
pip install graphviz
```

## Usage

Run gradient checks / tests:
```bash
python test.py
```

Build and train a small MLP:
```python
from neuralnet import MLP

model = MLP(3, [4, 4, 1])
x = [2.0, 3.0, -1.0]
out = model(x)
```

Visualize a computational graph:
```python
from draw_dot import draw_dot
draw_dot(out)
```

## Acknowledgments

Built while following [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd) and the [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) series.

## Author

Om Mathur — [GitHub](https://github.com/OmMathur23)
