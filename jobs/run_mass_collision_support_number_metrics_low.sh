#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=mc-k-metrics
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-2%1
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%A_%a.out
#SBATCH --error=logs/methods/%x-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
KS=(1 2 4)
K=${KS[$SLURM_ARRAY_TASK_ID]}
ROOT=results/mass_collision/noleak_highmass2x_support_k1_k2_k4_all_model_predictions_v1
OUT=$ROOT/methods/ours_action8_highmass2x/k${K}/step_4300/seed_20260827
.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$OUT/action_evaluation.yaml"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py --config "$OUT/video_evaluation.yaml" --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
touch "$OUT/complete"
