#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=sim-trackfix
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=10:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO" WANDB_MODE=disabled PYTHONUNBUFFERED=1

action_metrics() {
  .venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py \
    --config "$1" --force-state-reextract
}

state_metrics() {
  .venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
    --config "$1" --state-metrics-only
}

case "${1:?expected gravity, collision, or mass_friction}" in
  gravity)
    for config in \
      configs/evaluation/action_tasks/gravity80_ours_89519.yaml \
      configs/evaluation/action_tasks/standard_pooled_wm/gravity80_step5218.yaml; do
      action_metrics "$config"
      state_metrics "$config"
    done
    ;;
  collision)
    ours=configs/evaluation/action_tasks/mass_collision_linear_ours_90735_uniform_v2.yaml
    pooled=configs/evaluation/action_tasks/standard_pooled_wm/mass_collision_linear_step5225.yaml
    action_metrics "$ours"
    .venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
      --config "$ours" --lpips --lpips-net alex --lpips-device cuda
    action_metrics "$pooled"
    state_metrics "$pooled"
    ;;
  mass_friction)
    for config in \
      configs/evaluation/action_tasks/mass_friction_ours_91479.yaml \
      configs/evaluation/action_tasks/standard_pooled_wm/mass_friction_step3277_id.yaml \
      configs/evaluation/action_tasks/standard_pooled_wm/mass_friction_step3277_ood.yaml; do
      action_metrics "$config"
      state_metrics "$config"
    done
    ;;
  *)
    echo "Unknown task group: $1" >&2
    exit 2
    ;;
esac
