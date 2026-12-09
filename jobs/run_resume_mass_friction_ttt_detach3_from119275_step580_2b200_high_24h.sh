#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin
#SBATCH --qos=yejin
#SBATCH --job-name=mf84-ttt-r580
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export MALLOC_ARENA_MAX=2
export RUN_OUTPUT_ID=119275
export TTT_START_STEP=580
export TTT_RESUME_TAG=job119275-step580
export TTT_RESUME_CKPT="$PWD/outputs/method_benchmarks/joint_mass_friction/ttt_kqv_prequential6_detach3_4envpergpu/seed_20260719_job_119275/checkpoints/step-580.safetensors"
exec bash jobs/run_train_mass_friction_active84_baseline_2gpu_high_24h.sh ttt_detach3
