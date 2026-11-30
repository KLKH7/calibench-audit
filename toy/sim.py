"""A toy world with known odds, for training a tiny world model.

    python sim.py            # checks each scene's odds, writes data/<scene>.npz and a preview image

Every clip of a scene starts from the same first frame, as in CaliBench: nothing visible in frame 0
says how the clip will end. The randomness is drawn inside the simulator, so the true odds are known.

  fork    a ball drops onto a peg and bounces right with probability p, left otherwise
  wheel   a pointer spins on a disc whose red slice covers a share p, and stops on red or blue

A clip is an array of shape (FRAMES, size, size, 3), values 0 to 255. Models train at SIZE pixels;
the same scene can be drawn larger for pictures.
"""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SIZE, FRAMES, SCALE = 32, 16, 4            # drawn at SCALE times the size, then shrunk for smooth edges
BLUE, RED, INK, PAPER = (37, 99, 235), (220, 38, 38), (17, 17, 17), (250, 250, 247)
SLATE, SHINE, LINE = (148, 156, 168), (88, 92, 100), (226, 226, 220)

BALL, PEG_TIP, DROP_FROM, FLOOR = 0.08, 0.60, 0.12, 0.90      # fork layout, as fractions of the frame
CONTACT = PEG_TIP - BALL                                       # the ball's centre when it touches the peg


class Pen:
    """Draws in fractions of the frame, at SCALE times the final size."""

    def __init__(self, size):
        self.size, self.big = size, size * SCALE
        self.img = Image.new('RGB', (self.big, self.big), PAPER)
        self.d = ImageDraw.Draw(self.img)

    def px(self, *values):
        return [v * self.big for v in values]

    def dot(self, x, y, r, colour):
        self.d.ellipse(self.px(x - r, y - r, x + r, y + r), fill=colour)

    def frame(self):
        return np.asarray(self.img.resize((self.size, self.size), Image.LANCZOS))


# --- fork -------------------------------------------------------------------------------------------

def fork_position(u, right):
    """The ball's centre at progress u (0 to 1): it accelerates down to the peg, then bounces off in an arc."""
    if u < 0.5:
        return 0.5, DROP_FROM + (CONTACT - DROP_FROM) * (u / 0.5) ** 2
    v = (u - 0.5) * 2
    return 0.5 + (0.3 if right else -0.3) * v, CONTACT - 0.25 * v + 0.55 * v * v


def fork_clip(rng, p, size=SIZE):
    """Returns (clip, went_right)."""
    right = rng.random() < p                       # the only random draw: made once, hidden until the peg
    clip = []
    for t in range(FRAMES):
        x, y = fork_position(t / (FRAMES - 1), right)
        pen = Pen(size)
        pen.d.rectangle(pen.px(0, FLOOR, 0.5, 1), fill=BLUE)
        pen.d.rectangle(pen.px(0.5, FLOOR, 1, 1), fill=RED)
        pen.d.rectangle(pen.px(0.49, FLOOR - 0.05, 0.51, 1), fill=SLATE)                      # divider between the bins
        pen.d.polygon(list(zip(pen.px(0.5, 0.41, 0.59), pen.px(PEG_TIP, 0.73, 0.73))), fill=SLATE)
        pen.dot(x, y, BALL, INK)
        pen.dot(x - 0.025, y - 0.028, 0.022, SHINE)                                           # highlight on the ball
        clip.append(pen.frame())
    return np.stack(clip), right


def fork_outcome(frame, p=None):
    """Read the outcome from pixels alone: which side is the ball on? None unless there is one compact ball clear of the centre."""
    dark = (frame.sum(-1) < 200).astype(int)
    size = frame.shape[0]
    padded = np.pad(dark, 1)
    around = sum(padded[1 + dy:1 + dy + size, 1 + dx:1 + dx + size] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    ys, xs = np.nonzero(dark & (around >= 6))                              # keep the solid core; stray dark specks drop out
    compact = len(xs) > 0 and max(xs.std(), ys.std()) < 0.07 * size       # a real ball's spread is about 0.04
    if not compact or not 0.004 < len(xs) / size ** 2 < 0.04:
        return None
    offset = xs.mean() - (size - 1) / 2
    if abs(offset) < 0.15 * size:                                         # a finished clip ends 0.3 from the centre
        return None
    return bool(offset > 0)


# --- wheel ------------------------------------------------------------------------------------------

def pointer_angles(rng):
    """The pointer's angle at each frame, in degrees clockwise from 12 o'clock.

    Returns an array of length FRAMES that starts at 0. The last value decides the outcome.
    """
    total = rng.uniform(720, 1800)                 # 2 to 5 full turns: a whole number of turns, so every stop is equally likely
    u = np.linspace(0, 1, FRAMES)
    return total * (1 - (1 - u) ** 2)              # fast at first, easing to rest


def wheel_clip(rng, p, size=SIZE):
    """A pointer spins over a disc whose red slice runs clockwise from 12 o'clock. Returns (clip, on_red)."""
    angles = pointer_angles(rng)
    clip = []
    for a in angles:
        pen = Pen(size)
        pen.dot(0.5, 0.5, 0.45, LINE)                                                         # rim
        box = pen.px(0.08, 0.08, 0.92, 0.92)
        pen.d.ellipse(box, fill=BLUE)
        pen.d.pieslice(box, start=-90, end=-90 + 360 * p, fill=RED)
        tip = (0.5 + 0.36 * math.sin(math.radians(a)), 0.5 - 0.36 * math.cos(math.radians(a)))
        pen.d.line(pen.px(0.5, 0.5, *tip), fill=INK, width=2 * SCALE * size // SIZE)
        pen.dot(0.5, 0.5, 0.05, INK)
        clip.append(pen.frame())
    return np.stack(clip), bool(angles[-1] % 360 < 360 * p)


def wheel_outcome(frame, p):
    """Read the outcome from pixels alone: find the pointer's direction, then see which slice it is in."""
    ys, xs = np.nonzero(frame.sum(-1) < 200)
    c = (frame.shape[0] - 1) / 2
    far = np.hypot(xs - c, ys - c) > 0.12 * frame.shape[0]    # leave out the hub
    if far.sum() < 2:
        return None
    angle = math.degrees(math.atan2(xs[far].mean() - c, c - ys[far].mean())) % 360
    return angle < 360 * p


SCENES = {'fork': (fork_clip, fork_outcome), 'wheel': (wheel_clip, wheel_outcome)}


def dataset(scene, n, p, seed=0, size=SIZE):
    """n clips of a scene with true odds p. The same seed gives the same outcomes at any size."""
    make, _ = SCENES[scene]
    rng = np.random.default_rng(seed)
    clips, outcomes = zip(*(make(rng, p, size) for _ in range(n)))
    return np.stack(clips), np.array(outcomes)


def wilson(k, n, z=1.96):
    centre = (k / n + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(k / n * (1 - k / n) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def sheet(rows, labels, path, tile=112, every=2, gap=6, margin=150):
    """A labelled picture: one clip per row, every second frame. Small clips are enlarged without smoothing."""
    cols = len(rows[0][::every])
    out = Image.new('RGB', (margin + cols * (tile + gap), len(rows) * (tile + gap) + gap), 'white')
    d = ImageDraw.Draw(out)
    for r, (clip, label) in enumerate(zip(rows, labels)):
        y = gap + r * (tile + gap)
        d.text((10, y + tile // 2 - 6), label, fill=INK)
        for c, frame in enumerate(clip[::every]):
            how = Image.NEAREST if frame.shape[0] < tile else Image.LANCZOS
            out.paste(Image.fromarray(frame).resize((tile, tile), how), (margin + c * (tile + gap), y))
    out.save(path)


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    (here / 'data').mkdir(exist_ok=True)
    names = {'fork': ('goes right', 'goes left'), 'wheel': ('stops on red', 'stops on blue')}
    for scene, (_, read) in SCENES.items():
        for p in (0.75, 0.5):
            clips, outcomes = dataset(scene, 2000, p)
            read_back = np.array([read(c[-1], p) for c in clips])
            low, high = wilson(outcomes.sum(), len(outcomes))
            print(f'{scene} p={p}: observed {outcomes.mean():.3f} [{low:.3f}, {high:.3f}] | reader agrees on '
                  f'{(read_back == outcomes).mean():.1%} | same first frame: {bool((clips[:, 0] == clips[0, 0]).all())}')
            if p == 0.75:
                np.savez_compressed(here / 'data' / f'{scene}.npz', clips=clips, outcomes=outcomes, p=p)
                big, out = dataset(scene, 40, p, size=112)
                rows = [big[out][0], big[out][1], big[~out][0]]
                sheet(rows, [names[scene][0]] * 2 + [names[scene][1]], here / 'data' / f'{scene}_preview.png')
