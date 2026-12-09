#!/usr/bin/env bash
#SBATCH --job-name=tilt-fric80-metrics
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -u scripts/evaluation/evaluate_pushbox_tilt_transfer.py \
  --inference-root outputs/infer_pushbox_tilt_15env_event80_step7272_k1_20261106 \
  --workers 4
