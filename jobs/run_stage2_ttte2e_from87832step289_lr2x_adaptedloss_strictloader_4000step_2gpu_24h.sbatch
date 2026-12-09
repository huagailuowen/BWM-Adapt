#!/usr/bin/env bash
#SBATCH -J bwm-s2-s289strict
#SBATCH -A yejin
#SBATCH -p yejin
#SBATCH --gres=gpu:h200:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=260G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
bash jobs/run_stage2_ttte2e_from87832step289_lr2x_adaptedloss_strictloader_4000step_2gpu_24h.sh
