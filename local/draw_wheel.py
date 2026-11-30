"""First frame for the wheel scene: the disc spins, a fixed marker above it reads the outcome.

    python draw_wheel.py            # writes one first frame per scene

wheel25 is one-quarter red on blue, wheel75 three-quarters red (the control). gy25 and gy75 repeat
both in green on yellow, to see whether the effect belongs to red or to any small slice. The marker starts on a
colour boundary so the first frame favours neither colour.
"""
from pathlib import Path

from PIL import Image, ImageDraw

W, H, SCALE = 832, 480, 4
BLUE, RED, INK, PAPER = (37, 99, 235), (220, 38, 38), (17, 17, 17), (250, 250, 247)
GREEN, YELLOW = (22, 163, 74), (250, 204, 21)
CENTRE, RADIUS = (W // 2, H // 2 + 18), 190
# scene: (share of the slice, slice colour, colour of the rest, their names for the prompt)
SCENES = {'wheel25': (0.25, RED, BLUE, 'red', 'blue'), 'wheel75': (0.75, RED, BLUE, 'red', 'blue'),
          'gy25': (0.25, GREEN, YELLOW, 'green', 'yellow'), 'gy75': (0.75, GREEN, YELLOW, 'green', 'yellow')}


def draw(share=0.25, slice_colour=RED, rest=BLUE):
    img = Image.new('RGB', (W * SCALE, H * SCALE), PAPER)
    d = ImageDraw.Draw(img)
    cx, cy, r = CENTRE[0] * SCALE, CENTRE[1] * SCALE, RADIUS * SCALE
    box = [cx - r, cy - r, cx + r, cy + r]
    d.ellipse(box, fill=rest, outline=INK, width=3 * SCALE)
    d.pieslice(box, start=-90, end=-90 + 360 * share, fill=slice_colour, outline=INK, width=3 * SCALE)   # clockwise from 12 o'clock
    hub = 10 * SCALE
    d.ellipse([cx - hub, cy - hub, cx + hub, cy + hub], fill=INK)
    top, half, depth = cy - r - 6 * SCALE, 16 * SCALE, 34 * SCALE                # marker, tip just inside the rim
    d.polygon([(cx - half, top - depth), (cx + half, top - depth), (cx, top + 14 * SCALE)], fill=INK)
    return img.resize((W, H), Image.LANCZOS)


if __name__ == '__main__':
    for name, (share, a, b, _, _) in SCENES.items():
        out = Path(__file__).resolve().parent / f'{name}.png'
        draw(share, a, b).save(out)
        print(out.name)
