"""Scrutiny of audit.py's two readings, plus the effect of judge error on the ranking.

    python checks.py            # writes results/checks.json

  legible_scenes  calibration on the scenes where every model is legible, with rollout-level uncertainty
  judge           the paper's human check found the judge wrong on some videos. Flip labels at those rates
                  and see how far mnTV and the ranking move.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upstream'))
from compute_tv_band import analytic_e_tv, tv  # noqa: E402
from constants import K_BY_SCENE, MODELS, SCENE_PMF, SCENES  # noqa: E402

E0 = {s: [0.0] + [analytic_e_tv(n, SCENE_PMF[s]) for n in range(1, 33)] for s in SCENES}


def load(scene, model):
    """Outcomes as integers 0..k-1, with -1 for no legible outcome."""
    rollouts = json.loads((ROOT / 'upstream' / 'analysis' / f'{scene}_{model}_bins.json').read_text())['rollouts']
    k = K_BY_SCENE[scene]
    return np.array([r['bin'] - 1 if r['bin'] is not None and 1 <= r['bin'] <= k else -1 for r in rollouts])


def parts(scene, labels):
    valid = labels[labels >= 0]
    rho = len(valid) / len(labels)
    if not len(valid):
        return rho, 0.0, 1.0
    k = K_BY_SCENE[scene]
    e0 = E0[scene][len(valid)]
    excess = (tv(np.bincount(valid, minlength=k) / len(valid), SCENE_PMF[scene]) - e0) / (1 - e0)
    return rho, excess, (1 - rho) + rho * excess


def main():
    data = {(s, m): load(s, m) for s in SCENES for m in MODELS}
    rng = np.random.default_rng(0)
    out = {}

    for floor in [0.8, 0.5]:
        scenes = [s for s in SCENES if all(parts(s, data[s, m])[0] >= floor for m in MODELS)]
        point = {m: float(np.mean([parts(s, data[s, m])[1] for s in scenes])) for m in MODELS}
        boot = np.empty((10000, len(MODELS)))
        for b in range(10000):
            for j, m in enumerate(MODELS):
                boot[b, j] = np.mean([parts(s, rng.choice(data[s, m], size=len(data[s, m])))[1] for s in scenes])
        entry = {'scenes': scenes,
                 'mean_excess_tv': {m: {'value': round(point[m], 3),
                                        'interval_95': [round(float(q), 3) for q in np.quantile(boot[:, j], [0.025, 0.975])]}
                                    for j, m in enumerate(MODELS)},
                 'pairs': {}}
        for a, b in itertools.combinations(range(len(MODELS)), 2):
            lo, hi = np.quantile(boot[:, a] - boot[:, b], [0.025, 0.975])
            entry['pairs'][f'{MODELS[a]} - {MODELS[b]}'] = [round(point[MODELS[a]] - point[MODELS[b]], 3), round(float(lo), 3), round(float(hi), 3)]
        out[f'legible_scenes_rho_at_least_{floor}'] = entry

    # judge error at the pooled rates in the paper's human check (162 videos): of 107 videos the judge read, 4 were
    # null to a human and 2 of the other 103 had a different outcome; of 55 the judge called null, a human read 4.
    base = {m: float(np.mean([parts(s, data[s, m])[2] for s in SCENES])) for m in MODELS}
    base_order = sorted(MODELS, key=base.get)
    sims = np.empty((5000, len(MODELS)))
    for b in range(5000):
        for j, m in enumerate(MODELS):
            total = 0.0
            for s in SCENES:
                x = data[s, m].copy()
                k = K_BY_SCENE[s]
                valid, null = x >= 0, x < 0
                # the judge said legible: with some chance the video was really illegible, or a different outcome
                to_null = valid & (rng.random(len(x)) < 4 / 107)       # 4 of the 107 videos the judge read were null to a human
                wrong = valid & ~to_null & (rng.random(len(x)) < 2 / 103)
                # the judge said null: with some chance a human would read an outcome, taken from the reference
                to_valid = null & (rng.random(len(x)) < 4 / 55)
                x[to_null] = -1
                x[wrong] = rng.integers(0, k, size=int(wrong.sum()))
                x[to_valid] = rng.choice(k, size=int(to_valid.sum()), p=SCENE_PMF[s])
                total += parts(s, x)[2]
            sims[b, j] = total / len(SCENES)
    orders = [tuple(np.array(MODELS)[np.argsort(row)]) for row in sims]
    out['judge'] = {'mntv': {m: {'published': round(base[m], 3), 'with_judge_error_95': [round(float(q), 3) for q in np.quantile(sims[:, j], [0.025, 0.975])]}
                             for j, m in enumerate(MODELS)},
                    'share_same_full_order': round(float(np.mean([o == tuple(base_order) for o in orders])), 3),
                    'share_same_first': round(float(np.mean([o[0] == base_order[0] for o in orders])), 3),
                    'share_same_top_two': round(float(np.mean([o[:2] == tuple(base_order[:2]) for o in orders])), 3)}
    (ROOT / 'results' / 'checks.json').write_text(json.dumps(out, indent=1) + '\n')
    for key in out:
        if key.startswith('legible'):
            print(key, out[key]['scenes'])
            print({m: (v['value'], v['interval_95']) for m, v in out[key]['mean_excess_tv'].items()})
            print({k: v for k, v in out[key]['pairs'].items() if 'seedance' in k or 'cosmos' in k})
    print(out['judge'])


if __name__ == '__main__':
    main()
