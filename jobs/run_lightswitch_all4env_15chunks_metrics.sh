#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls4x15-metric
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export WANDB_MODE=disabled PYTHONUNBUFFERED=1

OURS=configs/evaluation/action_tasks/lightswitch_ours_95707_all4env_15chunks.yaml
POOLED=configs/evaluation/action_tasks/standard_pooled_wm/lightswitch_event33_step5756_all4env_15chunks.yaml
for config in "$OURS" "$POOLED"; do
  .venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$config"
  .venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
    --config "$config" --lpips --lpips-net alex --lpips-device cuda
done
