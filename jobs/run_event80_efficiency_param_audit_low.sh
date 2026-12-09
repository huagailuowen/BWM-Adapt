#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-param-audit
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$REPO/results/efficiency_analysis/param_audit:$REPO${PYTHONPATH:+:$PYTHONPATH}"

ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$REPO/results/efficiency_analysis/param_audit/job_${SLURM_JOB_ID}/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_param_audit_${SLURM_JOB_ID}_${ATTEMPT}"
SOURCE="$REPO/results/efficiency_analysis/compute_only_train/job_123581/attempt_r0_20260925T064601Z_haic-hgx-9"
mkdir -p "$RUN" "$SCRATCH" logs/methods
.venv/bin/python - "$SOURCE" "$RUN" "$SCRATCH" <<'PY'
import sys
from pathlib import Path
import yaml

source, run, scratch = map(Path, sys.argv[1:])
for method in ("standard", "ours"):
    cfg = yaml.safe_load((source / f"{method}.yaml").read_text())
    cfg["output"]["output_path"] = str(scratch / method / "checkpoints")
    cfg["output"]["save_steps"] = 10000
    cfg["output"]["checkpoint_save_minutes"] = 10000
    (run / f"{method}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

for method in standard ours; do
  export EFF_PARAM_AUDIT_PATH="$RUN/$method.json"
  if [[ "$method" == standard ]]; then entry=scripts/train.py; else entry=scripts/train_stage1_grouped_context.py; fi
  .venv/bin/python -m accelerate.commands.launch \
    --num_processes 1 --mixed_precision bf16 \
    "$entry" --config "$RUN/$method.yaml" >"$RUN/$method.log" 2>&1
  [[ -s "$EFF_PARAM_AUDIT_PATH" ]] || { printf '[fatal] missing audit for %s\n' "$method" >&2; exit 2; }
done
touch "$RUN/complete"
