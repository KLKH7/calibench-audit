"""Step 2: a network trained to predict the next frame, and what it does at a moment of chance.

    ../../mlx-env/bin/python predict.py            # trains on the fork scene, writes results/predict.json and a picture

The model sees the last two frames and outputs the next one. It is trained with squared error, so it
is a predictor, not a generator: the same input always gives the same output. The test is a rollout:
starting from frame 0 and feeding its own output back in, what clip does it produce?
"""
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import sim

HERE = Path(__file__).resolve().parent
P, SEED, STEPS, BATCH = 0.75, 0, 3000, 128


class NextFrame(nn.Module):
    """Five 3x3 convolutions. Input: two frames and each pixel's x, y position. Output: the change to the last frame."""

    def __init__(self, width=64):
        super().__init__()
        self.layers = [nn.Conv2d(8 if i == 0 else width, 3 if i == 4 else width, 3, padding=1) for i in range(5)]
        y, x = np.mgrid[:sim.SIZE, :sim.SIZE] / (sim.SIZE - 1)
        self.grid = mx.array(np.stack([x, y], -1)[None].astype(np.float32))

    def __call__(self, before, last):
        h = mx.concatenate([before, last, mx.broadcast_to(self.grid, (*last.shape[:3], 2))], axis=-1)
        for layer in self.layers[:-1]:
            h = nn.relu(layer(h))
        return last + self.layers[-1](h)


def pairs(clips):
    """Every (frame before, last frame, next frame) triple. At the start of a clip the first frame stands in for 'before'."""
    x = clips.astype(np.float32) / 255
    before = np.concatenate([x[:, :1], x[:, :-2]], axis=1)
    flat = lambda a: a.reshape(-1, *a.shape[2:])
    return flat(before), flat(x[:, :-1]), flat(x[:, 1:])


def train(model, clips):
    before, last, target = pairs(clips)
    optimiser = optim.Adam(learning_rate=1e-3)
    loss_fn = lambda m, b, l, t: ((m(b, l) - t) ** 2).mean()
    step = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(SEED)
    for i in range(STEPS):
        pick = rng.integers(0, len(last), BATCH)
        loss, grads = step(model, mx.array(before[pick]), mx.array(last[pick]), mx.array(target[pick]))
        optimiser.update(model, grads)
        mx.eval(model.parameters(), optimiser.state)
        if i % 500 == 0 or i == STEPS - 1:
            print(f'step {i}: loss {loss.item():.5f}', flush=True)
    return loss.item()


def rollout(model, first):
    """Start from one frame and feed the model its own output. Returns FRAMES frames, values 0 to 1."""
    frames = [first, first]
    for _ in range(sim.FRAMES - 1):
        nxt = mx.clip(model(mx.array(frames[-2][None]), mx.array(frames[-1][None])), 0, 1)
        frames.append(np.array(nxt[0]))
    return np.stack(frames[1:])


def ink(frame):
    """How much ball-coloured darkness is in the left and right halves, above the coloured bins and away from the peg."""
    dark = np.clip(sim.PAPER[0] / 255 - frame.mean(-1), 0, None)
    dark[int(0.84 * sim.SIZE):] = 0               # the bins and their divider
    dark[:, 13:19] = 0                            # the peg and the drop line sit in the middle columns
    half = sim.SIZE // 2
    return float(dark[:, :half].sum()), float(dark[:, half:].sum())


def to_image(frame):
    return (np.clip(frame, 0, 1) * 255).astype(np.uint8)


if __name__ == '__main__':
    mx.random.seed(SEED)
    clips, outcomes = sim.dataset('fork', 2000, P, seed=SEED)
    model = NextFrame()
    final_loss = train(model, clips)

    x = clips.astype(np.float32) / 255
    went_right, went_left = x[outcomes][0], x[~outcomes][0]
    rolled = rollout(model, x[0, 0])
    left, right = ink(rolled[-1])
    real = sum(ink(went_right[-1]))

    result = {'true_share_right': P, 'final_loss': round(final_loss, 6),
              'rollout_ink_left_vs_a_real_ball': round(left / real, 3),
              'rollout_ink_right_vs_a_real_ball': round(right / real, 3),
              'rollout_outcome_read_by_code': sim.fork_outcome(to_image(rolled[-1]))}
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results' / 'predict.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))
    np.save(HERE / 'results' / 'predict_rollout.npy', to_image(rolled))
    sim.sheet([to_image(went_right), to_image(went_left), to_image(rolled)],
              ['real: goes right', 'real: goes left', 'predictor rollout'], HERE / 'results' / 'predict_rollout.png')
