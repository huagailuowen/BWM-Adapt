#!/usr/bin/env bash
#SBATCH -J bwm-s2-warm-i5x
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
bash jobs/run_stage2_ttte2e_from_warmup_adaptedloss_innerlr5x_500step_2gpu_6h.sh
