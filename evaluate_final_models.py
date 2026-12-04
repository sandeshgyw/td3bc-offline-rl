"""Evaluate trusted local BC and TD3+BC checkpoints on paired environment seeds."""
import argparse
import csv
from pathlib import Path
import minari
import numpy as np
import torch
from torch import nn

DATASET_ID = 'mujoco/invertedpendulum/medium-v0'

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.max_action = max_action
        self.net = nn.Sequential(nn.Linear(state_dim, 256), nn.ReLU(),
                                 nn.Linear(256, 256), nn.ReLU(),
                                 nn.Linear(256, action_dim), nn.Tanh())
    def forward(self, state):
        return self.max_action * self.net(state)

def evaluate(path, dataset, seeds):
    # Only load checkpoints you created or otherwise trust.
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    actor = Actor(ckpt['stateDim'], ckpt['actionDim'], ckpt['maxAction'])
    actor.load_state_dict(ckpt['actor'])
    actor.eval()
    env = dataset.recover_environment()
    rows = []
    try:
        for seed in seeds:
            state, _ = env.reset(seed=seed)
            total = 0.0
            terminated = truncated = False
            with torch.inference_mode():
                for length in range(1, 1001):
                    x = (np.asarray(state, dtype=np.float32) - ckpt['stateMean']) / ckpt['stateStd']
                    action = actor(torch.as_tensor(x, dtype=torch.float32)).numpy()
                    state, reward, terminated, truncated, _ = env.step(action)
                    total += float(reward)
                    if terminated or truncated:
                        break
            rows.append((seed, total, length, int(terminated), int(truncated), int(length == 1000 and not terminated)))
    finally:
        env.close()
    return rows

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bc', default='bc_model.pt')
    p.add_argument('--td3bc', default='td3bc_model.pt')
    p.add_argument('--shared', default='td3bc_shared_model.pt')
    p.add_argument('--independent', default='td3bc_independent_model.pt')
    p.add_argument('--episodes', type=int, default=100)
    p.add_argument('--seed', type=int, default=1000)
    p.add_argument('--output', default='evaluation_results_final.csv')
    args = p.parse_args()
    if args.episodes < 1 or args.seed < 0:
        p.error('episodes must be positive and seed nonnegative')
    if not Path(args.bc).exists() and args.bc == 'bc_model.pt' and Path('bc_model(1).pt').exists():
        args.bc = 'bc_model(1).pt'
    torch.set_num_threads(1)
    dataset = minari.load_dataset(DATASET_ID)
    seeds = list(range(args.seed, args.seed + args.episodes))
    results = {}
    for name, path in [('BC', args.bc), ('TD3+BC', args.td3bc), ('Shared-lambda TD3+BC', args.shared), ('Independent-lambda TD3+BC', args.independent)]:
        rows = evaluate(path, dataset, seeds)
        results[name] = rows
        r = np.array([row[1] for row in rows])
        print(f'{name}: mean={r.mean():.2f}, std={r.std():.2f}, min={r.min():.2f}, max={r.max():.2f}, horizon completion={100*np.mean([row[5] for row in rows]):.1f}%')
    with open(args.output, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['algorithm','seed','return','episode_length','terminated','truncated','completed_1000_steps'])
        for name, rows in results.items():
            writer.writerows((name, *row) for row in rows)
    from itertools import combinations
    for baseline, candidate in combinations(results, 2):
        delta = np.array([b[1]-a[1] for a,b in zip(results[baseline], results[candidate])])
        print(f'Paired mean improvement ({candidate} vs {baseline}): {delta.mean():.2f}')
    print(f'Saved {args.output}')

if __name__ == '__main__':
    main()
