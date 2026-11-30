"""Count outcomes from a saved model without retraining.

    ../../mlx-env/bin/python evaluate.py results/flow_p75_s0.safetensors --n 2000 --sample-steps 30
"""
import argparse
import json

import mlx.core as mx
import numpy as np

import flow
import sim

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('weights')
    parser.add_argument('--n', type=int, default=2000)
    parser.add_argument('--sample-steps', type=int, nargs='+', default=[30])
    parser.add_argument('--p', type=float, default=0.75)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    model = flow.Flow()
    model.load_weights(args.weights)
    first_frame = flow.pack(sim.dataset('fork', 1, args.p)[0])[0][0]
    for steps in args.sample_steps:
        mx.random.seed(args.seed)
        made = flow.generate(model, first_frame, args.n, sample_steps=steps)
        result, read = flow.count(made, args.p)
        print(json.dumps({'sample_steps': steps, **result}))
        np.save(f'results/last_generated_{steps}.npy', made[:200])
