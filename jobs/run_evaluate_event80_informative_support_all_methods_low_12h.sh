#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=event80-all-metrics
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
mkdir -p logs/slurm "$TORCH_HOME"

CONFIG=${CONFIG:-configs/evaluation/event80/informative_support_complete_benchmark.yaml}
exec .venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$CONFIG"
