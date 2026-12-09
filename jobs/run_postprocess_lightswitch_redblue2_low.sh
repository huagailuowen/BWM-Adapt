#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ls-redblue2-metrics
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

CONFIGS=(
  configs/evaluation/action_tasks/lora_tta/lightswitch_physicalpress_step3289_red1blue1_all4env_query15_v1.yaml
  configs/evaluation/action_tasks/lightswitch_physicalpress_step3100_red1blue1_all4env_query15_v1.yaml
)
ROOTS=(
  results/lightswitch/physicalpress33_all4env_support8_query15_v1/methods/lora_tta_red1_blue1_matched_action/pooled_step_3289/seed_20260828
  results/lightswitch/physicalpress33_all4env_support8_query15_v1/methods/ours_red1_blue1_matched_action/step_3100/seed_20260828
)

for index in 0 1; do
  config=${CONFIGS[$index]}
  root=${ROOTS[$index]}
  test -s "$config" || { echo "[fatal] missing $config" >&2; exit 3; }
  test -s "$root/transfer/transfer_plan.json" || { echo "[fatal] missing transfer plan under $root" >&2; exit 3; }
  .venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$config"
  .venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
    --config "$config" --lpips --lpips-net alex --lpips-device cuda
  touch "$root/postprocess.complete"
  echo "[done] $root"
done
