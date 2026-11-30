"""Three questions about CaliBench's headline score, answered from its committed outcomes.

    python audit.py             # needs upstream/ (a clone of odysseyml/CaliBench); writes results/audit.json

  parts    how much of each model's mnTV is illegible rollouts, and how much is miscalibration among legible ones
  scenes   does the ranking of models survive dropping a scene, or resampling which scenes are in the benchmark?
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'upstream'))
from compute_tv_band import analytic_e_tv, tv  # noqa: E402
from constants import K_BY_SCENE, MODELS, PRETTY, SCENE_PMF, SCENES  # noqa: E402


def cell(scene, model):
    """(rho, excess, score) for one scene and model, exactly as compute_tv_band.py defines them."""
    rollouts = json.loads((ROOT / 'upstream' / 'analysis' / f'{scene}_{model}_bins.json').read_text())['rollouts']
    k, p0 = K_BY_SCENE[scene], SCENE_PMF[scene]
    valid = [r['bin'] for r in rollouts if r['bin'] is not None and 1 <= r['bin'] <= k]
    rho = len(valid) / len(rollouts)
    if not valid:
        return 0.0, 0.0, 1.0
    p_hat = np.bincount(np.array(valid) - 1, minlength=k) / len(valid)
    e0 = analytic_e_tv(len(valid), p0)
    excess = (tv(p_hat, p0) - e0) / (1 - e0)
    return rho, excess, (1 - rho) + rho * excess


def ranks(scores):
    order = sorted(MODELS, key=lambda m: scores[m])
    return {m: order.index(m) + 1 for m in MODELS}


def main():
    grid = {(s, m): cell(s, m) for s in SCENES for m in MODELS}
    score = np.array([[grid[s, m][2] for m in MODELS] for s in SCENES])   # scenes x models
    illegible = np.array([[1 - grid[s, m][0] for m in MODELS] for s in SCENES])
    miscal = score - illegible
    mntv = dict(zip(MODELS, score.mean(axis=0)))
    out = {'mntv': {m: round(float(v), 3) for m, v in mntv.items()}, 'rank': ranks(mntv)}

    out['parts'] = {m: {'illegible': round(float(illegible[:, j].mean()), 3),
                        'miscalibrated_when_legible': round(float(miscal[:, j].mean()), 3),
                        'share_illegible': round(float(illegible[:, j].mean() / score[:, j].mean()), 3)}
                    for j, m in enumerate(MODELS)}
    out['rank_by_part'] = {'illegible': ranks(dict(zip(MODELS, illegible.mean(axis=0)))),
                           'miscalibrated_when_legible': ranks(dict(zip(MODELS, miscal.mean(axis=0))))}
    # calibration among legible rollouts only, weighting each scene by how many rollouts were legible
    rho = 1 - illegible
    excess = np.array([[grid[s, m][1] for m in MODELS] for s in SCENES])
    cond = (rho * excess).sum(axis=0) / rho.sum(axis=0)
    out['excess_tv_given_legible'] = {m: round(float(v), 3) for m, v in zip(MODELS, cond)}
    out['rank_by_part']['excess_tv_given_legible'] = ranks(dict(zip(MODELS, cond)))

    drop = {}
    for i, s in enumerate(SCENES):
        rest = np.delete(score, i, axis=0).mean(axis=0)
        drop[s] = ranks(dict(zip(MODELS, rest)))
    out['rank_without_scene'] = drop
    out['scenes_that_change_some_rank'] = [s for s in SCENES if drop[s] != out['rank']]

    rng = np.random.default_rng(0)
    draws = score[rng.integers(0, len(SCENES), size=(20000, len(SCENES)))].mean(axis=1)   # resample scenes
    pairs = {}
    for a, b in itertools.combinations(range(len(MODELS)), 2):
        diff = draws[:, a] - draws[:, b]
        lo, hi = np.quantile(diff, [0.025, 0.975])
        wins = int((score[:, a] < score[:, b]).sum())
        losses = int((score[:, a] > score[:, b]).sum())
        pairs[f'{MODELS[a]} - {MODELS[b]}'] = {
            'difference': round(float(score[:, a].mean() - score[:, b].mean()), 3),
            'interval_95_resampling_scenes': [round(float(lo), 3), round(float(hi), 3)],
            'excludes_zero': bool(lo > 0 or hi < 0), 'scenes_first_better': wins, 'scenes_second_better': losses}
    out['pairs_resampling_scenes'] = pairs
    best = np.argmin(draws, axis=1)
    out['share_of_scene_resamples_ranked_first'] = {m: round(float((best == j).mean()), 3) for j, m in enumerate(MODELS)}
    (ROOT / 'results').mkdir(exist_ok=True)
    (ROOT / 'results' / 'audit.json').write_text(json.dumps(out, indent=1) + '\n')

    print('mnTV', out['mntv'])
    for m in MODELS:
        print(f"{PRETTY[m]:16}", out['parts'][m], 'cond', out['excess_tv_given_legible'][m])
    print('rank mnTV   ', out['rank'])
    for k, v in out['rank_by_part'].items():
        print('rank', k, v)
    print('scenes changing a rank when dropped:', out['scenes_that_change_some_rank'])
    for k, v in pairs.items():
        print(k, v)
    print('first:', out['share_of_scene_resamples_ranked_first'])


if __name__ == '__main__':
    main()
