"""Draws results/sweep.svg: share of clips going right against the number of sampling steps.

    python plot_sweep.py

Reads sweep.json (4, 8, 15 steps; the mirror at 100), offset.json and mirror.json (30 and 100 steps).
Plain SVG, no plotting library.
"""
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / 'results'
BLUE, ORANGE, INK, MUTED, GRID = '#2563eb', '#c2410c', '#111111', '#6b7280', '#e5e7eb'
W, H, LEFT, RIGHT, TOP, BOTTOM = 760, 420, 56, 200, 48, 48
STEPS = (4, 8, 15, 30, 100)


def collect():
    """{model: {steps: (share, low, high)}} and each model's training share."""
    load = lambda name: json.loads((RESULTS / name).read_text())
    cell = lambda r: (r['pooled_share_right'], *r['pooled_interval_95'])
    points = {'ema_p75_s10': {}, 'ema_p75_s11': {}, 'ema_p25_s10': {}}
    for r in load('sweep.json'):
        points[r['model']][r['sample_steps']] = cell(r)
    for r in load('offset.json'):
        points[f"ema_p75_s{r['train_seed']}"][30] = cell(r)
    m = load('mirror.json')
    points['ema_p25_s10'][30] = cell(m['mirror'])
    for r in m['steps']:
        points[f"ema_p75_s{r['train_seed']}"][100] = cell(r)
    return points, {'p75': load('offset.json')[0]['training_share_right'], 'p25': m['mirror']['training_share_right']}


def x(steps):
    return LEFT + (W - LEFT - RIGHT) * (math.log(steps) - math.log(3.4)) / (math.log(118) - math.log(3.4))


def y(share):
    return TOP + (H - TOP - BOTTOM) * (1 - share)


def series(pts, colour, marker):
    out = [f'<polyline fill="none" stroke="{colour}" stroke-width="2" points="'
           + ' '.join(f'{x(s):.1f},{y(pts[s][0]):.1f}' for s in STEPS) + '"/>']
    for s in STEPS:
        share, low, high = pts[s]
        out.append(f'<line x1="{x(s):.1f}" x2="{x(s):.1f}" y1="{y(low):.1f}" y2="{y(high):.1f}" stroke="{colour}" stroke-width="2"/>')
        if marker == 'circle':
            out.append(f'<circle cx="{x(s):.1f}" cy="{y(share):.1f}" r="4.5" fill="{colour}" stroke="white" stroke-width="2"/>')
        else:
            out.append(f'<rect x="{x(s) - 4:.1f}" y="{y(share) - 4:.1f}" width="8" height="8" fill="white" stroke="{colour}" stroke-width="2"/>')
    return out


if __name__ == '__main__':
    points, trained = collect()
    font = 'font-family="-apple-system, Helvetica, Arial, sans-serif"'
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" {font} font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="{LEFT}" y="22" font-size="14" font-weight="600" fill="{INK}">Fewer sampling steps push the odds towards the likelier side</text>',
           f'<text x="{LEFT}" y="38" fill="{MUTED}">Share of generated clips where the ball goes right. The 95% intervals are smaller than the markers.</text>']
    for share in (0, 0.25, 0.5, 0.75, 1):
        svg.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y(share):.1f}" y2="{y(share):.1f}" stroke="{GRID}"/>')
        svg.append(f'<text x="{LEFT - 8}" y="{y(share) + 4:.1f}" text-anchor="end" fill="{MUTED}">{share:.0%}</text>')
    for s in STEPS:
        svg.append(f'<text x="{x(s):.1f}" y="{H - BOTTOM + 18}" text-anchor="middle" fill="{MUTED}">{s}</text>')
    svg.append(f'<text x="{(LEFT + W - RIGHT) / 2:.1f}" y="{H - 10}" text-anchor="middle" fill="{MUTED}">Sampling steps (log scale)</text>')
    for key, colour in (('p75', BLUE), ('p25', ORANGE)):
        yy = y(trained[key])
        svg.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="{colour}" stroke-width="1.5" stroke-dasharray="5 4"/>')
        svg.append(f'<text x="{W - RIGHT + 10}" y="{yy + (16 if key == "p75" else -8):.1f}" fill="{MUTED}">training clips: {trained[key]:.1%}</text>')
    svg += series(points['ema_p75_s10'], BLUE, 'circle') + series(points['ema_p75_s11'], BLUE, 'square')
    svg += series(points['ema_p25_s10'], ORANGE, 'circle')
    top = y(points['ema_p75_s10'][100][0])
    svg.append(f'<text x="{W - RIGHT + 10}" y="{top - 22:.1f}" fill="{INK}" font-weight="600">Two models trained</text>')
    svg.append(f'<text x="{W - RIGHT + 10}" y="{top - 8:.1f}" fill="{INK}" font-weight="600">on 74% right</text>')
    svg.append(f'<text x="{W - RIGHT + 10}" y="{y(points["ema_p25_s10"][100][0]) + 22:.1f}" fill="{INK}" font-weight="600">Model trained on 25% right</text>')
    svg.append('</svg>')
    (RESULTS / 'sweep.svg').write_text('\n'.join(svg) + '\n')
