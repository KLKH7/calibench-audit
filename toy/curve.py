"""Experiment 1: does the model's sense of the odds change as it trains for longer?

    ../../mlx-env/bin/python curve.py            # writes results/curve.json

Trains the step 3 model and stops at set points to generate 1,000 clips and count outcomes. Two runs:
  true odds 75/25, a fresh seed   the main question: does 'share right' move towards 0.75 with training?
  true odds 50/50                 a control: with nothing to favour, the model should sit at 0.50
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import flow
import sim

HERE = Path(__file__).resolve().parent
RUNS = [{'p': 0.75, 'seed': 1, 'stops': [500, 1000, 2000, 4000, 8000, 16000]},
        {'p': 0.5, 'seed': 0, 'stops': [1000, 4000]}]


def run(p, seed, stops, batch=64, lr=3e-4, n=1000):
    mx.random.seed(seed)
    clips, outcomes = sim.dataset('fork', 2000, p, seed=seed)
    first, rest = flow.pack(clips)
    model, optimiser = flow.Flow(), optim.Adam(learning_rate=lr)
    step = nn.value_and_grad(model, flow.loss_fn)
    rng, recent, rows = np.random.default_rng(seed), [], []
    for i in range(1, max(stops) + 1):
        pick = rng.integers(0, len(rest), batch)
        loss, grads = step(model, mx.array(rest[pick]), mx.array(first[pick]))
        optimiser.update(model, grads)
        mx.eval(model.parameters(), optimiser.state)
        recent.append(loss.item())
        if i in stops:
            result, _ = flow.count(flow.generate(model, first[0], n), p)
            rows.append({'train_steps': i, 'loss': round(float(np.mean(recent[-500:])), 4), **result})
            print(json.dumps(rows[-1]), flush=True)
    model.save_weights(str(HERE / 'results' / f'flow_p{round(p * 100)}_s{seed}_long.safetensors'))
    return {'p': p, 'seed': seed, 'training_share_right': round(float(outcomes.mean()), 3), 'rows': rows}


if __name__ == '__main__':
    out = []
    for spec in RUNS:
        out.append(run(**spec))
        (HERE / 'results' / 'curve.json').write_text(json.dumps(out, indent=1) + '\n')
