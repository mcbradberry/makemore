# makemore

A character-level name generator, following Andrej Karpathy's
[makemore](https://github.com/karpathy/makemore) / "Neural Networks: Zero to Hero" series.

`main.py` trains a single-layer neural network (a 27×27 weight matrix) on a list
of names and then samples new, name-like strings from it. Each character is
one-hot encoded, passed through the weight matrix to produce log-counts, and
turned into next-character probabilities via softmax. Training is plain gradient
descent on the negative log-likelihood loss.

## Requirements

- Python ≥ 3.12
- [uv](https://docs.astral.sh/uv/) for dependency management
- Dependencies: `torch`, `numpy` (declared in `pyproject.toml`)

## Usage

```bash
uv run main.py
```

This trains for 100 steps (printing the loss each step) and then prints 5 sampled
names.

## Files

- `main.py` — training loop and sampling
- `names.txt` — training data, one name per line
- `pyproject.toml` / `uv.lock` — project metadata and pinned dependencies
