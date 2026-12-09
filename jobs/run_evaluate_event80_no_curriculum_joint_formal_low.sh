#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-nojoint-metrics
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
CONFIG=configs/evaluation/event80/all_active_joint_step5200_complete.yaml
METRICS=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/methods/all_active_joint_no_curriculum/step_5200/seed_20260708/metrics/complete_v1

# This job scores existing rollouts only. No Wan or BWM checkpoint is loaded.
.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$CONFIG"
.venv/bin/python scripts/evaluation/rescore_event80_actions.py \
  --metrics-root "$METRICS" \
  --target-config configs/evaluation/action_targets/event80_pushbox_image_space.yaml
.venv/bin/python scripts/evaluation/build_event80_formal_ablation_table.py
