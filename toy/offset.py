"""Experiment 4: is the small offset of the averaged models real?

    ../../mlx-env/bin/python offset.py            # writes results/offset.json

In experiment 3 every averaged model sent the ball right about 76.6% of the time. The training clips
were 74.4% right. But every model was sampled with the same noise, so they shared the same sampling
luck. Here two of those models are retrained and each is sampled five times with different noise,
2,000 clips a time. If the offset is luck, the five counts scatter around 74.4%. If it is real, they
stay above it. The averaged weights are saved this time.
"""
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

import ema
import flow
import sim

HERE = Path(__file__).resolve().parent
TRAIN_SEEDS, SAMPLE_SEEDS, P, DECAY = (10, 11), (1, 2, 3, 4, 5), 0.75, 0.999

if __name__ == '__main__':
    out = []
    clips, outcomes = sim.dataset('fork', 2000, P, seed=0)
    first_frame = flow.pack(clips[:1])[0][0]
    for seed in TRAIN_SEEDS:
        mx.random.seed(seed)
        model = flow.Flow()
        _, averages = ema.train(model, clips, seed)
        model.update(averages[DECAY])
        mx.savez(str(HERE / 'results' / f'ema_p75_s{seed}.npz'), **dict(tree_flatten(model.parameters())))
        right = legible = 0
        runs = []
        for s in SAMPLE_SEEDS:
            mx.random.seed(s)
            result, read = flow.count(flow.generate(model, first_frame, ema.N), P)
            runs.append({'sample_seed': s, 'share_right': result['share_right']})
            right += sum(r for r in read if r is not None)
            legible += result['legible']
            print(seed, runs[-1], flush=True)
        low, high = sim.wilson(right, legible)
        out.append({'train_seed': seed, 'training_share_right': round(float(outcomes.mean()), 3), 'runs': runs,
                    'pooled_share_right': round(right / legible, 4), 'pooled_interval_95': [round(low, 4), round(high, 4)],
                    'legible': legible})
        print(json.dumps(out[-1]), flush=True)
        (HERE / 'results' / 'offset.json').write_text(json.dumps(out, indent=1) + '\n')
