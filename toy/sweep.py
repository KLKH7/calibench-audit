"""Experiment 6: does the lean towards the likelier side grow as sampling steps fall?

    ../../mlx-env/bin/python sweep.py            # writes results/sweep.json

No training: the three saved, weight-averaged models are sampled at 4, 8 and 15 steps (three noise
seeds, 6,000 clips each), and the mirrored model also at 100 steps. The 30-step counts are already in
offset.json and mirror.json, and the 100-step counts for the 75% models in mirror.json.
If coarse steps sharpen the odds, 'share right' should climb as steps fall for the 75% models and
drop for the 25% model.
"""
import json
from pathlib import Path

import flow
import mirror
import sim

HERE = Path(__file__).resolve().parent
MODELS = [('ema_p75_s10', 0.75), ('ema_p75_s11', 0.75), ('ema_p25_s10', 0.25)]
CELLS = [(15, (1, 2, 3)), (8, (1, 2, 3)), (4, (1, 2, 3))]

if __name__ == '__main__':
    out = []
    for name, p in MODELS:
        clips, outcomes = sim.dataset('fork', 2000, p, seed=0)
        first_frame = flow.pack(clips[:1])[0][0]
        model = flow.Flow()
        model.load_weights(str(HERE / 'results' / f'{name}.npz'))
        for steps, seeds in CELLS + ([(100, (1, 2))] if p == 0.25 else []):
            row = {'model': name, 'training_share_right': round(float(outcomes.mean()), 4),
                   **mirror.sample(model, first_frame, p, seeds, sample_steps=steps)}
            row['share_legible'] = round(row['legible'] / (len(seeds) * 2000), 4)
            out.append(row)
            print(json.dumps(row), flush=True)
            (HERE / 'results' / 'sweep.json').write_text(json.dumps(out, indent=1) + '\n')
