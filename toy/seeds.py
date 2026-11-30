"""Experiment 2: how much does the model's sense of the odds vary from one training run to the next?

    ../../mlx-env/bin/python seeds.py            # writes results/seeds.json

Same data, same settings, same number of steps. Only the training seed changes (the model's starting
weights, the order of the data, the noise). Each trained model generates 2,000 clips with the same
sampling noise. A last run uses 50/50 data as a control.
"""
import json
from pathlib import Path

import mlx.core as mx

import flow
import sim

HERE = Path(__file__).resolve().parent
RUNS = [(0.75, s) for s in range(10, 16)] + [(0.5, 10), (0.5, 11)]
STEPS, N = 4000, 2000

if __name__ == '__main__':
    out = []
    for p, seed in RUNS:
        clips, outcomes = sim.dataset('fork', 2000, p, seed=0)          # the same 2,000 clips every time
        mx.random.seed(seed)
        model = flow.Flow()
        loss = flow.train(model, clips, STEPS, seed=seed)
        mx.random.seed(999)                                             # the same sampling noise every time
        result, _ = flow.count(flow.generate(model, flow.pack(clips[:1])[0][0], N), p)
        out.append({'train_seed': seed, 'loss': round(loss, 4), 'training_share_right': round(float(outcomes.mean()), 3), **result})
        print(json.dumps(out[-1]), flush=True)
        (HERE / 'results' / 'seeds.json').write_text(json.dumps(out, indent=1) + '\n')
