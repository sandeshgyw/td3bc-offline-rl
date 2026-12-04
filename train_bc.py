import random

import minari
import numpy as np
import torch
import torch.nn as nn


DATASET_ID = "mujoco/invertedpendulum/medium-v0"
SEED = 42
EPOCHS = 50
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
EVALUATION_EPISODES = 10
MAX_EPISODE_STEPS = 1000


class Actor(nn.Module):
    def __init__(self, stateDim, actionDim, maxAction):
        super().__init__()

        self.maxAction = maxAction

        self.net = nn.Sequential(
            nn.Linear(stateDim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, actionDim),
            nn.Tanh()
        )

    def forward(self, state):
        return self.maxAction * self.net(state)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset():
    dataset = minari.load_dataset(DATASET_ID)

    stateList = []
    actionList = []

    for episode in dataset.iterate_episodes():
        stateList.append(episode.observations[:-1])
        actionList.append(episode.actions)

    states = np.concatenate(stateList).astype(np.float32)
    actions = np.concatenate(actionList).astype(np.float32)

    print("States shape:", states.shape)
    print("Actions shape:", actions.shape)

    return dataset, states, actions


def normalize_states(states):
    stateMean = states.mean(axis=0)
    stateStd = states.std(axis=0) + 1e-6

    normalizedStates = (states - stateMean) / stateStd

    return normalizedStates, stateMean, stateStd


def train_model(actor, states, actions):
    optimizer = torch.optim.Adam(
        actor.parameters(),
        lr=LEARNING_RATE
    )

    lossFunction = nn.MSELoss()

    for epoch in range(EPOCHS):
        indices = torch.randperm(len(states))
        totalLoss = 0.0
        batchCount = 0

        for start in range(0, len(indices), BATCH_SIZE):
            batchIndices = indices[start:start + BATCH_SIZE]

            batchStates = states[batchIndices]
            batchActions = actions[batchIndices]

            predictedActions = actor(batchStates)
            loss = lossFunction(predictedActions, batchActions)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            totalLoss += loss.item()
            batchCount += 1

        averageLoss = totalLoss / batchCount

        print(
            f"Epoch {epoch + 1}/{EPOCHS}, "
            f"Loss: {averageLoss:.6f}"
        )


def evaluate_policy(actor, dataset, stateMean, stateStd):
    env = dataset.recover_environment()
    episodeReturns = []

    actor.eval()

    try:
        for episodeIndex in range(EVALUATION_EPISODES):
            state, info = env.reset(seed=SEED + episodeIndex)
            totalReward = 0.0

            for step in range(MAX_EPISODE_STEPS):
                normalizedState = (state - stateMean) / stateStd

                stateTensor = torch.tensor(
                    normalizedState,
                    dtype=torch.float32
                )

                with torch.no_grad():
                    action = actor(stateTensor).numpy()

                state, reward, terminated, truncated, info = env.step(action)

                totalReward += reward

                if terminated or truncated:
                    break

            episodeReturns.append(totalReward)

    finally:
        env.close()

    print("\nBehavior Cloning Evaluation")
    print("Average return:", np.mean(episodeReturns))
    print("Standard deviation:", np.std(episodeReturns))
    print("Individual returns:", episodeReturns)

    return episodeReturns


def main():
    set_seed(SEED)

    dataset, states, actions = load_dataset()

    normalizedStates, stateMean, stateStd = normalize_states(states)

    statesTensor = torch.tensor(normalizedStates)
    actionsTensor = torch.tensor(actions)

    stateDim = states.shape[1]
    actionDim = actions.shape[1]
    maxAction = float(dataset.action_space.high[0])

    actor = Actor(stateDim, actionDim, maxAction)

    print("\nTraining Behavior Cloning model...\n")

    train_model(actor, statesTensor, actionsTensor)

    torch.save(
        {
            "actor": actor.state_dict(),
            "stateMean": stateMean,
            "stateStd": stateStd,
            "maxAction": maxAction,
            "stateDim": stateDim,
            "actionDim": actionDim,
            "seed": SEED,
        },
        "bc_model.pt"
    )

    print("\nBC model saved to bc_model.pt")

    evaluate_policy(actor, dataset, stateMean, stateStd)


if __name__ == "__main__":
    main()
