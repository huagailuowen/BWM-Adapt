#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=mb-k4-all15-metrics
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%j.out
#SBATCH --error=logs/methods/%x-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
OUT=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k4_k2plus_random_unbalanced_balanced_dense15_v1/methods/ours/step_4300/seed_20260902
CONFIG=$OUT/all_actions_model_predictions/metrics_config.yaml
.venv/bin/python - "$OUT/action_evaluation_predict_all_actions.yaml" "$CONFIG" <<'PY'
import sys
from pathlib import Path
import yaml
source, target = map(Path, sys.argv[1:])
config = yaml.safe_load(source.read_text())
config['video_metrics_include_support_predictions'] = True
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(yaml.safe_dump(config, sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$CONFIG" \
  --output-dir "$OUT/all_actions_model_predictions/video_metrics" \
  --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
