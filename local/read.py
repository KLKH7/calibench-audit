"""Read a wheel clip with code, no AI judge.

    python read.py rollouts/wheel_s1.mp4.avi [more clips]

Two measurements per clip:
  red share   how much of the disc is red in each frame (it starts at 25%)
  outcome     the colour under the fixed marker in the last frame
"""
import subprocess
import sys

import numpy as np

from draw_wheel import CENTRE, RADIUS, SCENES, W, H


def frames(path):
    """Every frame of a clip as an array of shape (frames, H, W, 3), values 0 to 255."""
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).astype(int)


def disc_mask(inner=0.15, outer=0.9):
    """Pixels on the disc, leaving out the hub and the rim."""
    y, x = np.mgrid[:H, :W]
    d = np.hypot(x - CENTRE[0], y - CENTRE[1]) / RADIUS
    return (d > inner) & (d < outer)


def red_share(frame, mask):
    """Share of disc pixels that are more red than blue."""
    px = frame[mask]
    return float((px[:, 0] > px[:, 2]).mean())


def slice_share(frame, mask, a, b):
    """Share of disc pixels nearer to colour a than to colour b. For any pair of colours."""
    px = frame[mask]
    return float((((px - a) ** 2).sum(1) < ((px - b) ** 2).sum(1)).mean())


def marker_patch(frame, depth=40, half=8):
    """The pixels just under the marker's tip: a strip running from the rim towards the hub."""
    top = CENTRE[1] - int(RADIUS * 0.9)
    return frame[top:top + depth, CENTRE[0] - half:CENTRE[0] + half].reshape(-1, 3)


def outcome(patch):
    """'red', 'blue', or None when the patch is not clearly either.

    patch is an array of shape (pixels, 3) holding R, G, B from 0 to 255.
    """
    gap = patch[:, 0] - patch[:, 2]                 # red minus blue, per pixel
    red, blue = (gap > 40).mean(), (gap < -40).mean()
    if red >= 0.8:
        return 'red'
    if blue >= 0.8:
        return 'blue'
    return None


def still_moving(clip, mask):
    """Mean change per disc pixel between the last two frames, 0 to 255. Near zero means the wheel stopped."""
    return float(np.abs(clip[-1] - clip[-2])[mask].mean())


def summarise():
    """Read every clip under rollouts/<scene>/ and write ../results/wheel.json."""
    import json
    from pathlib import Path
    here, mask, out = Path(__file__).resolve().parent, disc_mask(), {}
    for folder in sorted(f for f in (here / 'rollouts').iterdir() if f.name in SCENES):
        rows = []
        _, a, b, _, _ = SCENES[folder.name]
        a, b = np.array(a), np.array(b)
        for path in sorted(folder.glob('s[0-9][0-9].avi')):
            clip = frames(str(path))
            rows.append({'seed': int(path.stem[1:]), 'red_first': round(slice_share(clip[0], mask, a, b), 3),
                         'red_last': round(slice_share(clip[-1], mask, a, b), 3),
                         'outcome': outcome(marker_patch(clip[-1])), 'end_motion': round(still_moving(clip, mask), 1)})
        last = [r['red_last'] for r in rows]
        out[folder.name] = {'clips': len(rows), 'red_first': rows[0]['red_first'] if rows else None,
                            'red_last_mean': round(float(np.mean(last)), 3) if rows else None,
                            'red_last_quartiles': [round(float(q), 3) for q in np.percentile(last, [25, 50, 75])] if rows else None,
                            'outcomes': {k: sum(r['outcome'] == k for r in rows) for k in ('red', 'blue', None)},
                            'rows': rows}
        print(folder.name, {k: v for k, v in out[folder.name].items() if k != 'rows'})
    (here.parent / 'results' / 'wheel.json').write_text(
        json.dumps({s: {**v, 'outcomes': {str(k): n for k, n in v['outcomes'].items()}} for s, v in out.items()}, indent=1) + '\n')


if __name__ == '__main__':
    if len(sys.argv) == 1:
        summarise()
    mask = disc_mask()
    for path in sys.argv[1:]:
        clip = frames(path)
        shares = [red_share(f, mask) for f in clip]
        print(path.split('/')[-1], 'red share first/middle/last:',
              ' '.join(f'{shares[i]:.0%}' for i in (0, len(clip) // 2, -1)),
              '| outcome:', outcome(marker_patch(clip[-1])))
