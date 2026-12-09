#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=sim-action-audit
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 ARROW_NUM_THREADS=1
if [[ -f /tmp/${USER}/bwm_shared_cache/mf_local_runtime_20261021/.full_ready ]]; then
    export PYTHONPATH="/tmp/${USER}/bwm_shared_cache/mf_local_runtime_20261021${PYTHONPATH:+:$PYTHONPATH}"
fi
exec .venv/bin/python scripts/evaluation/audit_sim_cross_environment_actions.py
