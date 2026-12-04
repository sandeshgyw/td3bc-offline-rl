"""Train independent-lambda TD3+BC variant on the same fixed Minari dataset as train_bc.py.

Run: python train_td3bc_independent.py --steps 200000
No environment transitions are added to the training dataset.
"""
import argparse
import copy
import random

import minari
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATASET_ID = "mujoco/invertedpendulum/medium-v0"
SEED = 42
BATCH_SIZE = 256
LEARNING_RATE = 3e-4
DISCOUNT = 0.99
TAU = 0.005
POLICY_NOISE = 0.2
NOISE_CLIP = 0.5
POLICY_FREQ = 2
ALPHA = 2.5
EVALUATION_EPISODES = 10
MAX_EPISODE_STEPS = 1000


class Actor(nn.Module):
    def __init__(self, stateDim, actionDim, maxAction):
        super().__init__()
        self.maxAction = maxAction
        self.net = nn.Sequential(
            nn.Linear(stateDim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, actionDim), nn.Tanh(),
        )

    def forward(self, state):
        return self.maxAction * self.net(state)


class Critic(nn.Module):
    def __init__(self, stateDim, actionDim):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(stateDim + actionDim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(stateDim + actionDim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        inputs = torch.cat([state, action], dim=1)
        return self.q1(inputs), self.q2(inputs)

    def q1_value(self, state, action):
        return self.q1(torch.cat([state, action], dim=1))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset():
    dataset = minari.load_dataset(DATASET_ID)
    stateList, nextStateList = [], []
    actionList, rewardList, doneList = [], [], []

    for episode in dataset.iterate_episodes():
        actions = np.asarray(episode.actions)
        count = len(actions)
        states = np.asarray(episode.observations)
        rewards = np.asarray(episode.rewards)
        terminations = np.asarray(episode.terminations)
        truncations = np.asarray(episode.truncations)
        if not (len(states) == count + 1 and len(rewards) == count
                and len(terminations) == count and len(truncations) == count):
            raise ValueError("Unexpected Minari episode transition lengths")
        stateList.append(states[:-1])
        nextStateList.append(states[1:])
        actionList.append(actions)
        rewardList.append(rewards)
        # Match the original TD3+BC implementation: bootstrap across time-limit
        # truncation, but never across a true terminal state.
        doneList.append(terminations.astype(np.float32))

    states = np.concatenate(stateList).astype(np.float32)
    nextStates = np.concatenate(nextStateList).astype(np.float32)
    actions = np.concatenate(actionList).astype(np.float32)
    rewards = np.concatenate(rewardList).astype(np.float32).reshape(-1, 1)
    dones = np.concatenate(doneList).astype(np.float32).reshape(-1, 1)

    stateMean = states.mean(axis=0)
    stateStd = states.std(axis=0) + 1e-6
    states = (states - stateMean) / stateStd
    nextStates = (nextStates - stateMean) / stateStd

    print(f"Loaded {len(states):,} fixed transitions from {DATASET_ID}")
    print(f"States: {states.shape}, actions: {actions.shape}")
    return dataset, (states, actions, nextStates, rewards, dones), stateMean, stateStd


def evaluate_policy(actor, dataset, stateMean, stateStd, seed, device):
    env = dataset.recover_environment()
    returns = []
    actor.eval()
    try:
        for episodeIndex in range(EVALUATION_EPISODES):
            state, _ = env.reset(seed=seed + episodeIndex)
            episodeReturn = 0.0
            for _ in range(MAX_EPISODE_STEPS):
                normalizedState = (np.asarray(state, dtype=np.float32) - stateMean) / stateStd
                stateTensor = torch.as_tensor(normalizedState, dtype=torch.float32, device=device).unsqueeze(0)
                with torch.no_grad():
                    action = actor(stateTensor).cpu().numpy()[0]
                state, reward, terminated, truncated, _ = env.step(action)
                episodeReturn += float(reward)
                if terminated or truncated:
                    break
            returns.append(episodeReturn)
    finally:
        env.close()
        actor.train()
    return returns


def soft_update(source, target, tau):
    with torch.no_grad():
        for sourceParam, targetParam in zip(source.parameters(), target.parameters()):
            targetParam.mul_(1.0 - tau).add_(tau * sourceParam)


def train_model(dataset, transitions, stateMean, stateStd, steps, seed, evalInterval, bcWeight):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training device: {device}")
    states, actions, nextStates, rewards, dones = [
        torch.as_tensor(array, dtype=torch.float32, device=device)
        for array in transitions
    ]
    stateDim = states.shape[1]
    actionDim = actions.shape[1]
    maxAction = float(np.asarray(dataset.action_space.high).max())
    actor = Actor(stateDim, actionDim, maxAction).to(device)
    actorTarget = copy.deepcopy(actor)
    critic = Critic(stateDim, actionDim).to(device)
    criticTarget = copy.deepcopy(critic)
    actorOptimizer = torch.optim.Adam(actor.parameters(), lr=LEARNING_RATE)
    criticOptimizer = torch.optim.Adam(critic.parameters(), lr=LEARNING_RATE)
    rng = np.random.default_rng(seed)
    history = []
    lastActorLoss = float("nan")
    lastLambda = float("nan")

    for step in range(1, steps + 1):
        indices = torch.as_tensor(rng.integers(0, len(states), size=BATCH_SIZE), device=device)
        batchStates = states[indices]
        batchActions = actions[indices]
        batchNextStates = nextStates[indices]
        batchRewards = rewards[indices]
        batchDones = dones[indices]

        with torch.no_grad():
            noise = (torch.randn_like(batchActions) * POLICY_NOISE).clamp(-NOISE_CLIP, NOISE_CLIP)
            nextActions = (actorTarget(batchNextStates) + noise).clamp(-maxAction, maxAction)
            targetQ1, targetQ2 = criticTarget(batchNextStates, nextActions)
            targetQ = batchRewards + (1.0 - batchDones) * DISCOUNT * torch.minimum(targetQ1, targetQ2)

        currentQ1, currentQ2 = critic(batchStates, batchActions)
        criticLoss = F.mse_loss(currentQ1, targetQ) + F.mse_loss(currentQ2, targetQ)
        criticOptimizer.zero_grad(set_to_none=True)
        criticLoss.backward()
        criticOptimizer.step()

        if step % POLICY_FREQ == 0:
            predictedActions = actor(batchStates)
            qValues = critic.q1_value(batchStates, predictedActions)
            # Retain baseline convention: lambda is computed from dataset-action Q-values,
            # detached so gradients do not flow through its normalization.
            with torch.no_grad():
                datasetQ = critic.q1_value(batchStates, batchActions)
                lambdaValue = ALPHA / datasetQ.abs().mean().clamp(min=1e-6)
            bcLoss = F.mse_loss(predictedActions, batchActions)
            actorLoss = -lambdaValue * qValues.mean() + bcWeight * bcLoss
            actorOptimizer.zero_grad(set_to_none=True)
            actorLoss.backward()
            actorOptimizer.step()
            soft_update(critic, criticTarget, TAU)
            soft_update(actor, actorTarget, TAU)
            lastActorLoss = float(actorLoss.item())
            lastLambda = float(lambdaValue.item())

        if step == 1 or step % evalInterval == 0 or step == steps:
            episodeReturns = evaluate_policy(actor, dataset, stateMean, stateStd, seed, device)
            meanReturn = float(np.mean(episodeReturns))
            stdReturn = float(np.std(episodeReturns))
            history.append([step, meanReturn, stdReturn, float(criticLoss.item()), lastActorLoss, lastLambda])
            print(f"Step {step:>7,}/{steps:,} | return {meanReturn:7.2f} ± {stdReturn:6.2f} "
                  f"| critic loss {criticLoss.item():.4f} | actor loss {lastActorLoss:.4f} "
                  f"| lambda {lastLambda:.4f}", flush=True)

    checkpoint = {
        "actor": actor.cpu().state_dict(),
        "stateMean": stateMean,
        "stateStd": stateStd,
        "maxAction": maxAction,
        "stateDim": stateDim,
        "actionDim": actionDim,
        "seed": seed,
        "steps": steps,
        "datasetId": DATASET_ID,
        "alpha": ALPHA,
        "bcWeight": bcWeight,
        "variant": "independent_lambda",
    }
    torch.save(checkpoint, "td3bc_independent_model.pt")
    np.savetxt("td3bc_independent_training_history.csv", np.asarray(history), delimiter=",",
               header="step,mean_return,std_return,critic_loss,actor_loss,lambda", comments="")
    print("Saved td3bc_independent_model.pt and td3bc_independent_training_history.csv")
    print("Final evaluation returns:", episodeReturns)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--eval-interval", type=int, default=10_000)
    parser.add_argument("--bc-weight", type=float, default=0.1)
    args = parser.parse_args()
    if not np.isfinite(args.bc_weight) or args.bc_weight < 0:
        parser.error("--bc-weight must be finite and nonnegative")
    if args.steps <= 0 or args.eval_interval <= 0:
        parser.error("--steps and --eval-interval must be positive")
    set_seed(args.seed)
    dataset, transitions, stateMean, stateStd = load_dataset()
    train_model(dataset, transitions, stateMean, stateStd, args.steps, args.seed, args.eval_interval, args.bc_weight)


if __name__ == "__main__":
    main()
