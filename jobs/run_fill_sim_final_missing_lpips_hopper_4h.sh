#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=sim-lpips-fill
#SBATCH -p yejin-lo
#SBATCH --constraint=hopper
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch

CONFIGS=(
  configs/evaluation/action_tasks/gravity80_ours_uniform5id5ood_strict_v1.yaml
  configs/evaluation/action_tasks/standard_pooled_wm/mass_collision_noleak_step8000_id5_ood5_balanced_v4.yaml
  configs/evaluation/action_tasks/lightswitch_physicalpress_step3100_all4env_support8_query15_v1.yaml
  configs/evaluation/action_tasks/standard_pooled_wm/lightswitch_physicalpress_step3289_all4env_support8_query15_v1.yaml
)

for config in "${CONFIGS[@]}"; do
  echo "[lpips] config=$config"
  .venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
    --config "$config" --lpips --lpips-net alex --lpips-device cuda
done

echo "[table] rebuilding final simulation comparison"
.venv/bin/python scripts/evaluation/build_sim_pooled_vs_ours_table.py
echo "[done] all missing final-table LPIPS entries filled"
