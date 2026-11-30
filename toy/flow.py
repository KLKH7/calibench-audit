"""Step 3: a small generative model of whole clips, and whether its outcomes match the true odds.

    ../../mlx-env/bin/python flow.py                 # train on the fork scene, generate 500 clips, count outcomes
    ../../mlx-env/bin/python flow.py --steps 200     # quick run to check speed

The model is a flow-matching model, the family most current video generators belong to. It learns a velocity: given a noisy clip and how far along it is (t from 0 = pure noise to 1 = clean clip), which way should every pixel move? To generate, start from noise and follow the velocity in small steps.
Different noise gives a different clip, so this model can commit to one outcome per run.

Like an image-to-video model, it is given the first frame and generates the other 15 frames together.
"""
import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

import sim

HERE = Path(__file__).resolve().parent
OUT = (sim.FRAMES - 1) * 3                   # the 15 generated frames, stacked as channels


class Block(nn.Module):
    """Two convolutions with a shortcut. The time signal is added between them."""

    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(8, cout, pytorch_compatible=True), nn.GroupNorm(8, cout, pytorch_compatible=True)
        self.time = nn.Linear(tdim, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else None

    def __call__(self, x, temb):
        h = nn.silu(self.n1(self.c1(x))) + self.time(temb)[:, None, None, :]
        h = nn.silu(self.n2(self.c2(h)))
        return h + (x if self.skip is None else self.skip(x))


class Flow(nn.Module):
    """A small U-Net: shrink the picture twice so far-apart pixels can inform each other, then grow it back."""

    def __init__(self, width=64, tdim=128):
        super().__init__()
        self.tdim = tdim
        self.t1, self.t2 = nn.Linear(tdim, tdim), nn.Linear(tdim, tdim)
        self.inp = nn.Conv2d(OUT + 3, width, 3, padding=1)
        self.d1, self.down1 = Block(width, width, tdim), nn.Conv2d(width, width, 3, stride=2, padding=1)
        self.d2, self.down2 = Block(width, width * 2, tdim), nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1)
        self.m1, self.m2 = Block(width * 2, width * 2, tdim), Block(width * 2, width * 2, tdim)
        self.u2, self.u1 = Block(width * 4, width * 2, tdim), Block(width * 3, width, tdim)
        self.up = nn.Upsample(scale_factor=2.0, mode='nearest')
        self.out = nn.Conv2d(width, OUT, 3, padding=1)

    def time_embedding(self, t):
        freqs = mx.exp(-math.log(1000) * mx.arange(self.tdim // 2) / (self.tdim // 2))
        angles = t[:, None] * 1000 * freqs[None]
        return self.t2(nn.silu(self.t1(mx.concatenate([mx.sin(angles), mx.cos(angles)], axis=-1))))

    def __call__(self, x, t, first):
        temb = self.time_embedding(t)
        a = self.d1(self.inp(mx.concatenate([x, first], axis=-1)), temb)        # 32 x 32
        b = self.d2(self.down1(a), temb)                                         # 16 x 16
        h = self.m2(self.m1(self.down2(b), temb), temb)                          # 8 x 8
        h = self.u2(mx.concatenate([self.up(h), b], axis=-1), temb)
        h = self.u1(mx.concatenate([self.up(h), a], axis=-1), temb)
        return self.out(h)


def pack(clips):
    """Clips (n, frames, h, w, 3) in 0..255 -> first frame (n, h, w, 3) and the rest as channels (n, h, w, 45), in -1..1."""
    x = clips.astype(np.float32) / 127.5 - 1
    rest = x[:, 1:].transpose(0, 2, 3, 1, 4).reshape(len(x), sim.SIZE, sim.SIZE, OUT)
    return x[:, 0], rest


def unpack(first, rest):
    """The inverse of pack: back to clips in 0..255."""
    n = len(rest)
    frames = np.asarray(rest).reshape(n, sim.SIZE, sim.SIZE, sim.FRAMES - 1, 3).transpose(0, 3, 1, 2, 4)
    clips = np.concatenate([np.asarray(first)[:, None], frames], axis=1)
    return ((np.clip(clips, -1, 1) + 1) * 127.5).round().astype(np.uint8)


def loss_fn(model, clean, first):
    """Flow matching: mix each clean clip with noise at a random point t, and ask for the direction from noise to clean."""
    t = mx.random.uniform(shape=(clean.shape[0],))
    noise = mx.random.normal(clean.shape)
    tt = t[:, None, None, None]
    mixed = (1 - tt) * noise + tt * clean
    return ((model(mixed, t, first) - (clean - noise)) ** 2).mean()


def train(model, clips, steps, batch=64, lr=3e-4, seed=0):
    first, rest = pack(clips)
    optimiser = optim.Adam(learning_rate=lr)
    step = nn.value_and_grad(model, loss_fn)
    rng, start, recent = np.random.default_rng(seed), time.time(), []
    for i in range(steps):
        pick = rng.integers(0, len(rest), batch)
        loss, grads = step(model, mx.array(rest[pick]), mx.array(first[pick]))
        optimiser.update(model, grads)
        mx.eval(model.parameters(), optimiser.state)
        recent.append(loss.item())
        if (i + 1) % 500 == 0 or i == steps - 1:
            print(f'step {i + 1}: loss {np.mean(recent[-500:]):.4f} ({(i + 1) / (time.time() - start):.1f} steps/s)', flush=True)
    return float(np.mean(recent[-500:]))


def generate(model, first_frame, n, sample_steps=30, batch=250):
    """n clips from the same first frame. Start from noise and take sample_steps equal steps along the learned velocity."""
    clips = []
    for start in range(0, n, batch):
        k = min(batch, n - start)
        first = mx.broadcast_to(mx.array(first_frame)[None], (k, *first_frame.shape))
        x = mx.random.normal((k, sim.SIZE, sim.SIZE, OUT))
        for i in range(sample_steps):
            x = x + model(x, mx.full((k,), i / sample_steps), first) / sample_steps
            mx.eval(x)
        clips.append(unpack(first, x))
    return np.concatenate(clips)


def count(clips, p):
    """Outcome of each clip, read from its last frame. Returns shares and a 95% interval among readable clips."""
    read = [sim.fork_outcome(c[-1]) for c in clips]
    legible = [r for r in read if r is not None]
    k, n = sum(legible), len(legible)
    low, high = sim.wilson(k, n) if n else (None, None)
    return {'clips': len(read), 'legible': n, 'share_legible': round(n / len(read), 3),
            'share_right': round(k / n, 3) if n else None,
            'interval_95': [round(low, 3), round(high, 3)] if n else None, 'true_share_right': p}, read


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=4000)
    parser.add_argument('--p', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--n', type=int, default=500)
    args = parser.parse_args()

    mx.random.seed(args.seed)
    clips, outcomes = sim.dataset('fork', 2000, args.p, seed=args.seed)
    model = Flow()
    final_loss = train(model, clips, args.steps, seed=args.seed)

    first_frame = pack(clips[:1])[0][0]
    made = generate(model, first_frame, args.n)
    result, read = count(made, args.p)
    result.update(train_steps=args.steps, seed=args.seed, final_loss=round(final_loss, 4),
                  training_share_right=round(float(outcomes.mean()), 3))
    print(json.dumps(result, indent=1))

    if args.steps >= 1000:
        tag = f'p{round(args.p * 100)}_s{args.seed}'
        (HERE / 'results').mkdir(exist_ok=True)
        (HERE / 'results' / f'flow_{tag}.json').write_text(json.dumps(result, indent=1) + '\n')
        model.save_weights(str(HERE / 'results' / f'flow_{tag}.safetensors'))
        label = lambda r: 'unreadable' if r is None else 'right' if r else 'left'
        sim.sheet(list(made[:6]), [f'generated: {label(r)}' for r in read[:6]], HERE / 'results' / f'flow_{tag}.png')
