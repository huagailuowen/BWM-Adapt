#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=mbg-mis4400-metric
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
CONFIG=configs/evaluation/multi_background_pushbox/misresume_step4400_complete_benchmark.yaml

cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$CONFIG"
.venv/bin/python scripts/evaluation/build_sim_pooled_vs_ours_table.py

echo "[done] multi-background metrics, LPIPS, and comparison table updated"
