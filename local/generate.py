"""Generate the wheel clips on this machine with stable-diffusion.cpp.

    python generate.py              # 32 clips of wheel25, 16 of wheel75, 8 each of gy25 and gy75; skips clips already made

Each clip is the same first frame and prompt with a different seed, so the seed is the only source
of variation. Model: Wan 2.2 TI2V 5B Turbo, 4-bit, 8 steps, 832x480, 33 frames.
"""
import subprocess
import time
from pathlib import Path

from draw_wheel import SCENES

HERE = Path(__file__).resolve().parent
MODELS = HERE / 'models'
PROMPT = ('A flat 2D animation of a prize wheel seen from the front. The round wheel, {mix}, spins quickly '
          'around its centre, gradually slows down, and comes to a complete stop. The black triangular marker '
          'above the wheel is fixed and never moves. The wheel keeps its shape and its colours stay solid and '
          'sharp. Static camera, plain white background.')
CLIPS = {'wheel25': 32, 'wheel75': 16, 'gy25': 8, 'gy75': 8}
PLAN = [(scene, seed) for seed in range(1, 33) for scene, n in CLIPS.items() if seed <= n]


def mix(scene):
    share, _, _, a, b = SCENES[scene]
    return f'three-quarters {b} and one-quarter {a}' if share < 0.5 else f'three-quarters {a} and one-quarter {b}'


def generate(scene, seed):
    out = HERE / 'rollouts' / scene / f's{seed:02d}.avi'
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix('.partial.avi')
    subprocess.run([str(HERE / 'sdcpp/build/bin/sd-cli'), '-M', 'vid_gen',
                    '--diffusion-model', str(MODELS / 'Wan2_2-TI2V-5B-Turbo-Q4_K_S.gguf'),
                    '--t5xxl', str(MODELS / 'umt5-xxl-encoder-Q3_K_S.gguf'),
                    '--tae', str(MODELS / 'taew2_2.safetensors'),
                    '-i', str(HERE / f'{scene}.png'), '-p', PROMPT.format(mix=mix(scene)),
                    '--cfg-scale', '1.0', '--sampling-method', 'euler', '--flow-shift', '3.0', '--steps', '8',
                    '-W', '832', '-H', '480', '--video-frames', '33', '--fps', '16', '-s', str(seed),
                    '-o', str(partial)], check=True, capture_output=True)
    partial.rename(out)


if __name__ == '__main__':
    start = time.time()
    for n, (scene, seed) in enumerate(PLAN, 1):
        generate(scene, seed)
        print(f'{n}/{len(PLAN)} {scene} seed {seed} at {round((time.time() - start) / 60)} min', flush=True)
