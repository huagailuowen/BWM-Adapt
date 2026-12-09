#!/usr/bin/env bash
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
mkdir -p logs
srun -A yejin \
  -p yejin-interactive \
  --gres=gpu:2 \
  --cpus-per-task=32 \
  --mem=260G \
  --time=02:00:00 \
  --pty bash -lc 'cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt && bash jobs/run_stage2_ttte2e_sweep_2gpu_2h.sh'
