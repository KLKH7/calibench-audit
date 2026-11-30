"""Experiment 5: why do the averaged models lean about 2 points towards 'right'?

    ../../mlx-env/bin/python mirror.py            # writes results/mirror.json

Experiment 4 found both averaged models at about 76.5% right against 74.4% in their training clips.
Two tests separate the possible causes:

  mirror   train one model on a scene where right is the UNLIKELY side (25%), then sample 10,000 clips.
           Sharpening (the likelier side gets likelier) predicts below the training share.
           A plain rightward bias predicts above it.
  steps    re-sample the two saved models with 100 sampling steps instead of 30, on the same noise.
           If coarse steps cause the lean, it shrinks.
"""
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

import ema
import flow
import sim

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'


def sample(model, first_frame, p, seeds, sample_steps=30):
    """Pooled outcome count over several sampling seeds, 2,000 clips each."""
    right = legible = 0
    runs = []
    for s in seeds:
        mx.random.seed(s)
        result, read = flow.count(flow.generate(model, first_frame, ema.N, sample_steps=sample_steps), p)
        runs.append(result['share_right'])
        right += sum(r for r in read if r is not None)
        legible += result['legible']
        print(sample_steps, s, result['share_right'], flush=True)
    low, high = sim.wilson(right, legible)
    return {'sample_steps': sample_steps, 'runs': runs, 'pooled_share_right': round(right / legible, 4),
            'pooled_interval_95': [round(low, 4), round(high, 4)], 'legible': legible}


if __name__ == '__main__':
    out = {}

    clips, outcomes = sim.dataset('fork', 2000, 0.25, seed=0)
    first_frame = flow.pack(clips[:1])[0][0]
    mx.random.seed(10)
    model = flow.Flow()
    _, averages = ema.train(model, clips, 10)
    model.update(averages[0.999])
    mx.savez(str(RESULTS / 'ema_p25_s10.npz'), **dict(tree_flatten(model.parameters())))
    out['mirror'] = {'train_seed': 10, 'training_share_right': round(float(outcomes.mean()), 4),
                     **sample(model, first_frame, 0.25, (1, 2, 3, 4, 5))}
    (RESULTS / 'mirror.json').write_text(json.dumps(out, indent=1) + '\n')

    out['steps'] = []
    for seed in (10, 11):
        model = flow.Flow()
        model.load_weights(str(RESULTS / f'ema_p75_s{seed}.npz'))
        out['steps'].append({'train_seed': seed, **sample(model, first_frame, 0.75, (1, 2), sample_steps=100)})
        (RESULTS / 'mirror.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))
