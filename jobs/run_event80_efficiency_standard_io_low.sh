#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-std-io
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_ROOT="$REPO/results/efficiency_analysis/standard_io/job_${SLURM_JOB_ID}"
for marker in "$RUN_ROOT"/attempt_*/complete; do
  if [[ -f "$marker" ]]; then
    printf '[benchmark_already_complete] %s\n' "${marker%/complete}"
    exit 0
  fi
done
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$RUN_ROOT/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_standard_io_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE" logs/methods
printf '[benchmark_run] path=%s\n' "$RUN"

(
  flock 9
  if [[ ! -e "$MODEL/.copy_complete" && ! -e "$MODEL/.bwm_stage_complete" ]]; then
    rsync -aL models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 9
  [[ -s "$BLM" ]] || rsync -aL ckpt/BLM/step-12000.safetensors "$BLM"
) 9>"$CACHE/BLM-step-12000.lock"

.venv/bin/python - "$RUN" "$SCRATCH" "$MODEL" "$BLM" <<'PY'
import sys
from pathlib import Path
import yaml

run, scratch, model, blm = map(Path, sys.argv[1:])
cfg = yaml.safe_load(Path(
    "configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml"
).read_text())
metadata = Path(cfg["dataset"]["dataset_metadata_path"]).read_text().splitlines()
if len(metadata) < 72:
    raise RuntimeError(f"Expected at least 72 Event80 clips, found {len(metadata)}")
subset = run / "standard_72_clips.jsonl"
subset.write_text("\n".join(metadata[:72]) + "\n")
cfg["dataset"]["dataset_metadata_path"] = str(subset)
cfg["model"]["model_paths"] = str(model)
cfg["training"]["batch_size"] = 6
cfg["training"]["num_epochs"] = 1
cfg["output"]["ckpt_path"] = str(blm)
cfg["output"]["output_path"] = str(scratch / "checkpoints")
cfg["output"]["save_steps"] = 10000
cfg["output"]["checkpoint_save_minutes"] = 10000
cfg["output"]["checkpoint_keep_last"] = 1
(run / "standard.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

export PYTHONPATH="$REPO/results/efficiency_analysis/instrument:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export EFF_METHOD=standard_io EFF_TRACE="$RUN/optimizer.jsonl"
export EFF_DATALOADER_TRACE="$RUN/dataloader.jsonl"
.venv/bin/python -m accelerate.commands.launch --num_processes 1 --mixed_precision bf16 \
  scripts/train.py --config "$RUN/standard.yaml"

.venv/bin/python - "$RUN" <<'PY'
import csv, json, statistics, sys
from pathlib import Path
run = Path(sys.argv[1])
optim = [json.loads(line) for line in (run / "optimizer.jsonl").read_text().splitlines()]
data = [json.loads(line) for line in (run / "dataloader.jsonl").read_text().splitlines()]
if len(optim) != 12 or len(data) != 12:
    raise RuntimeError(f"Expected 12 optimizer and 12 dataloader events, got {len(optim)} and {len(data)}")
steady = list(zip(optim, data))[2:]
row = {
    "method": "standard_pooled_wm",
    "clips_per_step": 6,
    "warmup_steps": 2,
    "measured_steps": len(steady),
    "median_optimizer_window_s": round(statistics.median(o["duration_s"] for o, _ in steady), 4),
    "median_dataloader_fetch_s": round(statistics.median(d["duration_s"] for _, d in steady), 4),
    "median_io_inclusive_step_s": round(statistics.median(o["duration_s"] + d["duration_s"] for o, d in steady), 4),
    "peak_allocated_gib": round(max(o["max_allocated_bytes"] for o, _ in steady) / 2**30, 4),
}
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(row))
    writer.writeheader()
    writer.writerow(row)
print(json.dumps(row, indent=2))
PY
touch "$RUN/complete"
printf '%s\n' "$RUN" > "$RUN_ROOT/latest_complete_path.txt"
