"""Experiment 7: does distilling a model to few steps keep its odds, or sharpen them like plain few-step sampling?

    ../../mlx-env/bin/python distill.py            # writes results/distill.json

Experiment 6 found that running a model with fewer sampling steps pushes its odds towards the likelier
side. Fast video models are not run that way: they are distilled, that is, retrained so that few steps
reproduce what many steps did. This uses progressive distillation (Salimans and Ho, 2022):

  a student, starting as a copy of the teacher, learns to cover in ONE step the ground the teacher
  covers in TWO. Then the student becomes the teacher and the step count halves again: 32, 16, 8, 4.

For each saved model, and at each step count, three things are sampled on the same noise:
  naive       the original model simply run with that many steps (as in experiment 6)
  distilled   the student trained for that many steps
  and both are compared with the original at 32 steps, clip by clip: same noise, same outcome?
"""
import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map

import flow
import sim

HERE = Path(__file__).resolve().parent
MODELS = [('ema_p75_s10', 0.75), ('ema_p25_s10', 0.25)]
BASE, STAGES, SEEDS = 32, (16, 8, 4), (1, 2, 3)
BATCH, LR, DECAY = 64, 1e-4, 0.998


def copy_of(model):
    twin = flow.Flow()
    twin.update(model.parameters())
    return twin


def distill(teacher, clips, n, train_steps, seed=0):
    """A student that does in one step of size 1/n what the teacher does in two steps of size 1/(2n)."""
    first, rest = flow.pack(clips)
    student, optimiser = copy_of(teacher), optim.Adam(learning_rate=LR)
    half = 1 / (2 * n)

    def loss_fn(student, clean, first):
        t = mx.random.randint(0, n, (clean.shape[0],)).astype(mx.float32) / n      # only the times the student will visit
        tt = t[:, None, None, None]
        x = (1 - tt) * mx.random.normal(clean.shape) + tt * clean
        v1 = teacher(x, t, first)                                                  # teacher's first half step
        v2 = teacher(x + half * v1, t + half, first)                               # and its second, from where the first landed
        return ((student(x, t, first) - mx.stop_gradient((v1 + v2) / 2)) ** 2).mean()

    step = nn.value_and_grad(student, loss_fn)
    rng, recent, average = np.random.default_rng(seed), [], student.parameters()
    for i in range(train_steps):
        pick = rng.integers(0, len(rest), BATCH)
        loss, grads = step(student, mx.array(rest[pick]), mx.array(first[pick]))
        optimiser.update(student, grads)
        keep = min(DECAY, (1 + i) / (10 + i))
        average = tree_map(lambda a, w: keep * a + (1 - keep) * w, average, student.parameters())
        mx.eval(student.parameters(), optimiser.state, average)
        recent.append(loss.item())
    student.update(average)                                                        # generate from the averaged weights, as before
    return student, float(np.mean(recent[-200:]))


def outcomes(model, first_frame, steps, n):
    """The outcome of every clip, over all sampling seeds. The same seed gives the same noise at any step count."""
    read = []
    for s in SEEDS:
        mx.random.seed(s)
        read += [sim.fork_outcome(c[-1]) for c in flow.generate(model, first_frame, n, sample_steps=steps)]
    return read


def summary(read, reference):
    legible = [r for r in read if r is not None]
    low, high = sim.wilson(sum(legible), len(legible))
    both = [(r, b) for r, b in zip(read, reference) if r is not None and b is not None]
    return {'share_right': round(sum(legible) / len(legible), 4), 'interval_95': [round(low, 4), round(high, 4)],
            'share_legible': round(len(legible) / len(read), 4),
            'same_outcome_as_32_steps': round(sum(r == b for r, b in both) / len(both), 4)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-steps', type=int, default=2000)
    parser.add_argument('--n', type=int, default=2000)
    parser.add_argument('--out', default='distill.json')
    args = parser.parse_args()

    out = []
    for name, p in MODELS:
        clips, real = sim.dataset('fork', 2000, p, seed=0)
        first_frame = flow.pack(clips[:1])[0][0]
        original = flow.Flow()
        original.load_weights(str(HERE / 'results' / f'{name}.npz'))
        reference = outcomes(original, first_frame, BASE, args.n)
        row = {'model': name, 'training_share_right': round(float(real.mean()), 4),
               'original_32_steps': summary(reference, reference), 'stages': []}
        teacher = original
        for n in STAGES:
            teacher, loss = distill(teacher, clips, n, args.train_steps)
            row['stages'].append({'steps': n, 'distill_loss': round(loss, 5),
                                  'naive': summary(outcomes(original, first_frame, n, args.n), reference),
                                  'distilled': summary(outcomes(teacher, first_frame, n, args.n), reference)})
            print(name, json.dumps(row['stages'][-1]), flush=True)
            if args.train_steps >= 1000:
                mx.savez(str(HERE / 'results' / f'{name}_distilled_{n}.npz'), **dict(tree_flatten(teacher.parameters())))
        out.append(row)
        (HERE / 'results' / args.out).write_text(json.dumps(out, indent=1) + '\n')
