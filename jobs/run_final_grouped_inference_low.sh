#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=grouped-final-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%j.out
#SBATCH --error=logs/methods/%x-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
exec .venv/bin/python scripts/methods/prepare_final_grouped_inference.py --kind "$EVAL_KIND" --job "$TRAIN_JOB" --dim "$CONTEXT_DIM"
