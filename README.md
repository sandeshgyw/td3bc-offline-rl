# Offline reinforcement learning: TD3+BC coefficient ablation

CS 5325 Reinforcement Learning | Final project

## Overview
Compare behavior cloning (BC), a TD3+BC baseline, shared adaptive weighting, and independently controlled BC weighting on the fixed Minari dataset `mujoco/invertedpendulum/medium-v0` (99,075 transitions). No evaluation transitions are added to training. The actor has two 256-unit ReLU hidden layers and a bounded tanh output. Training seed: 42. BC: 50 epochs; TD3+BC variants: 200,000 updates each. Evaluation: 100 matched reset seeds (1000–1099), maximum horizon 1,000 steps.

## Setup
The experiments and analysis were conducted using Python 3.12.16 on macOS (Apple Silicon). Direct dependencies are pinned in requirements.txt, and the complete installed package snapshot is provided in environment_versions.txt.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import minari; minari.download_dataset('mujoco/invertedpendulum/medium-v0')"
```

## Reproduce evaluation and figures
From this directory, with the environment activated:

```sh
bash run.sh
```

This evaluates the included trained checkpoints into `evaluation_results_reproduced.csv` and regenerates figures/statistics from the original submitted evaluation CSV. To regenerate figures from the reproduced evaluation instead, run `python analyze_results.py --input evaluation_results_reproduced.csv`. The original evaluation CSV is preserved. Only load trusted local PyTorch checkpoints.

To regenerate figures without simulation: `python analyze_results.py`.

## Retrain (optional)
`bash run.sh --train` runs all four training scripts before evaluation. It refuses to overwrite existing checkpoints or training histories: copy the scripts and dependencies into a fresh directory without the supplied checkpoints/histories before using this option. Training uses CPU unless the script selects another available device. Results may vary across hardware and package versions.

## Methods
Let Q denote the mean critic estimate for policy actions and BC the mean squared action imitation error. The baseline actor loss is `-lambda * Q + BC`; shared weighting uses `-lambda * Q + lambda * BC`; independent weighting uses `-lambda * Q + 0.1 * BC`. All TD3 variants calculate lambda as 2.5 divided by the mean absolute critic estimate on dataset actions (clamped denominator). This differs from the published reference implementation, which normalizes using policy-action Q estimates. The shared loss has equal relative coefficients on Q and BC, with adaptive overall scaling. The independent coefficient 0.1 is an exploratory choice, not an optimized value.

## Results
| Model | Mean return | Population SD | Horizon completion |
|---|---:|---:|---:|
| BC | 132.18 | 25.48 | 0% |
| Baseline TD3+BC | 172.18 | 33.92 | 0% |
| Shared lambda | 1000.00 | 0.00 | 100% |
| Independent lambda | 262.56 | 78.88 | 0% |

Shared weighting reached perfect checkpoint evaluation at 60,000 updates and achieved it at 11 of 21 logged checkpoints; independent weighting first did so at 100,000 updates and achieved it at 6 of 21 checkpoints. Both showed performance drops. Final checkpoints, not best checkpoints, are compared. Paired t-tests and confidence intervals describe variation across evaluation seeds for fixed trained models; p-values are unadjusted. One training seed, one dataset, and one independent coefficient limit generalization. No BC training-history CSV was supplied, so learning curves include only TD3 variants. BC and TD3 variants have different training budgets.

## Files
- `train_*.py`: original experiment implementations.
- `*_model.pt`: final actor checkpoints and normalization metadata.
- `*_training_history.csv`: logged TD3 variant training evaluations.
- `evaluate_final_models.py`: matched-seed evaluation.
- `evaluation_results_final.csv`: original 400 episode records.
- `analyze_results.py`: figures and statistics.
- `results/`: PNG/PDF figures and CSV tables.
- `requirements.txt`, `run.sh`: setup and execution.

## Reference
Fujimoto, S., & Gu, S. S. (2021). A Minimalist Approach to Offline Reinforcement Learning. NeurIPS 34. https://arxiv.org/abs/2106.06860 ; reference code: https://github.com/sfujim/TD3_BC

## Reproducibility verification

The complete evaluation and analysis pipeline was successfully
executed on December 4, 2026, using Python 3.12.16.

- All four saved model checkpoints were evaluated.
- All 400 evaluation episodes were reproduced.
- Original and reproduced evaluation tables both contained 400 rows and 7 columns.
- Pandas DataFrame equality comparison returned True.
- All statistical tables and figures were successfully regenerated.

This verifies exact evaluation reproducibility using the supplied
checkpoints in the tested software environment. Independent training
reproducibility and cross-platform reproducibility were not tested.

## Dataset provenance

- Dataset: mujoco/invertedpendulum/medium-v0
- Author: Kallinteris Andreas
- Distribution platform: Farama Foundation Minari
- Environment: InvertedPendulum-v5
- Collection algorithm: Stable Baselines3 SAC
- Collection policy training: 10,000 steps
- Collection policy performance: approximately 100 steps
- Dataset size: 21.5 MB
- Episodes: 1,040
- Transitions: 99,075
- Dataset creation Minari version: 0.5.2

Dataset generation source:
https://github.com/Farama-Foundation/minari-dataset-generation-scripts

The raw dataset is not redistributed in this repository.
It is downloaded through Minari using the setup instructions.
The local dataset metadata does not specify a license.

## Experiment configuration

experiment_config.json documents the dataset, architecture,
training hyperparameters, random seeds and evaluation protocol.

It is a descriptive configuration snapshot. The training scripts
use internal constants and command-line arguments.
