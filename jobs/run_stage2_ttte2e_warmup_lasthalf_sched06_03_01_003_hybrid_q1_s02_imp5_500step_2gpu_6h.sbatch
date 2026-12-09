#!/usr/bin/env bash
#SBATCH -J bwm-s2-hybrid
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
bash jobs/run_stage2_ttte2e_warmup_lasthalf_sched06_03_01_003_hybrid_q1_s02_imp5_500step_2gpu_6h.sh
