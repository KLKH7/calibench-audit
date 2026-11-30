"""Experiment 3: does averaging the weights over training steady the model's sense of the odds?

    ../../mlx-env/bin/python ema.py            # writes results/ema.json

Experiment 2 (seeds.py) found that models differing only in training seed sent the ball right anywhere
from 64% to 91% of the time. Those models generated from the weights as they stood at the last step.
Real diffusion training keeps a running average of the weights (an EMA) and generates from that.

Each run here repeats a seeds.py run exactly, and keeps two running averages alongside it. The averages
do not touch training, so one run gives three models to compare on the same sampling noise:
  raw        the weights at the last step (should match seeds.py)
  ema_0.99   an average over roughly the last 100 steps
  ema_0.999  an average over roughly the last 1,000 steps
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map

import flow
import sim

HERE = Path(__file__).resolve().parent
RUNS = [(0.75, s) for s in range(10, 16)] + [(0.5, 10), (0.5, 11)]
STEPS, N, BATCH, LR = 4000, 2000, 64, 3e-4
DECAYS = (0.99, 0.999)


def train(model, clips, seed):
    """The same loop as flow.train, plus a running average of the weights for each decay."""
    first, rest = flow.pack(clips)
    optimiser = optim.Adam(learning_rate=LR)
    step = nn.value_and_grad(model, flow.loss_fn)
    rng, recent = np.random.default_rng(seed), []
    averages = {d: model.parameters() for d in DECAYS}
    for i in range(STEPS):
        pick = rng.integers(0, len(rest), BATCH)
        loss, grads = step(model, mx.array(rest[pick]), mx.array(first[pick]))
        optimiser.update(model, grads)
        for d in DECAYS:
            keep = min(d, (1 + i) / (10 + i))                 # lean on the newest weights early, when the average is young
            averages[d] = tree_map(lambda a, w: keep * a + (1 - keep) * w, averages[d], model.parameters())
        mx.eval(model.parameters(), optimiser.state, averages)
        recent.append(loss.item())
    return float(np.mean(recent[-500:])), averages


def measure(model, first_frame, p):
    mx.random.seed(999)                                       # the same sampling noise for every model
    result, _ = flow.count(flow.generate(model, first_frame, N), p)
    return {k: result[k] for k in ('share_right', 'interval_95', 'share_legible')}


if __name__ == '__main__':
    out = []
    for p, seed in RUNS:
        clips, _ = sim.dataset('fork', 2000, p, seed=0)
        first_frame = flow.pack(clips[:1])[0][0]
        mx.random.seed(seed)
        model = flow.Flow()
        loss, averages = train(model, clips, seed)
        row = {'p': p, 'train_seed': seed, 'loss': round(loss, 4), 'raw': measure(model, first_frame, p)}
        for d in DECAYS:
            model.update(averages[d])
            row[f'ema_{d}'] = measure(model, first_frame, p)
        out.append(row)
        print(json.dumps(row), flush=True)
        (HERE / 'results' / 'ema.json').write_text(json.dumps(out, indent=1) + '\n')
