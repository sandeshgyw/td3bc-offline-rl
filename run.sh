#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" == '--train' ]]; then
  shopt -s nullglob
  existing=(*_model.pt *_training_history.csv)
  if (( ${#existing[@]} )); then echo 'Existing checkpoints or histories found. Use a fresh directory to retrain.' >&2; exit 1; fi
  python train_bc.py
  python train_td3bc.py --steps 200000 --eval-interval 10000
  python train_td3bc_shared.py --steps 200000 --eval-interval 10000
  python train_td3bc_independent.py --steps 200000 --eval-interval 10000 --bc-weight 0.1
  python evaluate_final_models.py --output evaluation_results_reproduced.csv
  python analyze_results.py --input evaluation_results_reproduced.csv
else
  python evaluate_final_models.py --output evaluation_results_reproduced.csv
  python analyze_results.py
fi
