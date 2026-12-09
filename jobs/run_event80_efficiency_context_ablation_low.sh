#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-ctx-bw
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
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$REPO/results/efficiency_analysis/context_backward_ablation/job_${SLURM_JOB_ID}/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_context_backward_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE" logs/methods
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
source = Path("configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml")
metadata = Path(yaml.safe_load(source.read_text())["dataset"]["dataset_metadata_path"])
rows = metadata.read_text().splitlines()[:72]
if len(rows) != 72:
    raise RuntimeError("Expected 72 training clips")
subset = run / "same_72_clips.jsonl"
subset.write_text("\n".join(rows) + "\n")
for name, mode, train_encoder in (
    ("no_context", "none", False),
    ("context_frozen", "both", False),
    ("context_trainable", "both", True),
):
    cfg = yaml.safe_load(source.read_text())
    cfg["dataset"]["dataset_metadata_path"] = str(subset)
    cfg["model"]["model_paths"] = str(model)
    cfg["physical_context"]["physical_context_mode"] = mode
    cfg["physical_context"]["physical_context_dim"] = 32
    cfg["physical_context"]["physical_context_tokens"] = 1
    cfg["physical_context"]["physical_context_hidden_dim"] = 128 if mode == "both" else 0
    cfg["physical_context"]["physical_context_init_value"] = 0.5
    cfg["training"]["trainable_models"] = (
        "dit,action_encoder,physical_context_encoder"
        if train_encoder else "dit,action_encoder"
    )
    cfg["training"]["batch_size"] = 6
    cfg["training"]["num_epochs"] = 1
    cfg["output"]["ckpt_path"] = str(blm)
    cfg["output"]["output_path"] = str(scratch / name / "checkpoints")
    cfg["output"]["save_steps"] = 10000
    cfg["output"]["checkpoint_save_minutes"] = 10000
    cfg["output"]["checkpoint_keep_last"] = 1
    (run / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

for variant in no_context context_frozen context_trainable; do
  printf '[profile_start] variant=%s epoch=%s\n' "$variant" "$(date +%s)"
  .venv/bin/python -m accelerate.commands.launch \
    --num_processes 1 --mixed_precision bf16 \
    scripts/evaluation/profile_event80_training_phases.py \
    --method standard --trace "$RUN/$variant.jsonl" \
    --config "$RUN/$variant.yaml" >"$RUN/$variant.log" 2>&1
  printf '[profile_done] variant=%s epoch=%s\n' "$variant" "$(date +%s)"
done

.venv/bin/python - "$RUN" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
fields = (
    "profile_window_s", "model_forward_s", "backward_s",
    "optimizer_step_s", "unattributed_s", "peak_allocated_gib",
    "model_forward_calls", "backward_calls",
)
rows = []
for variant in ("no_context", "context_frozen", "context_trainable"):
    with (run / f"{variant}.jsonl").open() as handle:
        events = [json.loads(line) for line in handle]
    measured = events[2:12]
    if len(measured) != 10:
        raise RuntimeError(f"Incomplete {variant}: {len(measured)} updates")
    row = {"variant": variant, "measured_updates": len(measured)}
    for field in fields:
        row[field] = round(statistics.median(item[field] for item in measured), 4)
    rows.append(row)
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
PY
touch "$RUN/complete"
