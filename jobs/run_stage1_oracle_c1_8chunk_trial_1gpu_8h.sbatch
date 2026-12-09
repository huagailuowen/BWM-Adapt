#!/usr/bin/env bash
#SBATCH -J bwm-s1-c1trial
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
bash jobs/run_stage1_oracle_c1_8chunk_trial_1gpu_8h.sh
