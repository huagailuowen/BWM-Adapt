#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-phase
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

RUN_ROOT="$REPO/results/efficiency_analysis/phase_profile/job_${SLURM_JOB_ID}"
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$RUN_ROOT/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_phase_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE" logs/methods
printf '[profile_run] %s\n' "$RUN"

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
sources = {
    "standard": "configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml",
    "ours": "configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml",
    "dino": "configs/train/train_push_box_event80_active35_dinov2_temporal_attention_k1_3envpergpu_2gpu_24h.yaml",
}
for method, source in sources.items():
    cfg = yaml.safe_load(Path(source).read_text())
    cfg["model"]["model_paths"] = str(model)
    cfg["output"]["ckpt_path"] = str(blm)
    cfg["output"]["output_path"] = str(scratch / method / "checkpoints")
    cfg["output"]["save_steps"] = 10000
    cfg["output"]["checkpoint_save_minutes"] = 10000
    cfg["output"]["checkpoint_keep_last"] = 1
    if method == "standard":
        rows = Path(cfg["dataset"]["dataset_metadata_path"]).read_text().splitlines()
        if len(rows) < 72:
            raise RuntimeError("Standard profile needs 72 clips")
        subset = run / "standard_72_clips.jsonl"
        subset.write_text("\n".join(rows[:72]) + "\n")
        cfg["dataset"]["dataset_metadata_path"] = str(subset)
        cfg["training"]["batch_size"] = 6
        cfg["training"]["num_epochs"] = 1
    elif method == "ours":
        group = cfg["grouped_context_stage1"]
        group["grouped_context_friction_groups_per_update"] = 1
        group["grouped_context_actions_per_update"] = 6
        group["grouped_context_microbatches_per_update"] = 6
        group["grouped_context_structured_updates"] = 24
        group["grouped_context_curriculum_initial_model_steps"] = 12
        group["grouped_context_curriculum_new_context_steps"] = 12
        group["grouped_context_curriculum_all_context_steps"] = 12
        group["grouped_context_curriculum_model_steps"] = 12
    else:
        dino = cfg["dinov2_amortized_context"]
        dino["dinov2_support_k"] = 1
        dino["dinov2_environments_per_rank"] = 1
        dino["dinov2_queries_per_environment"] = 6
        dino["dinov2_max_updates"] = 12
    (run / f"{method}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

for method in standard ours dino; do
  printf '[profile_start] method=%s epoch=%s\n' "$method" "$(date +%s)"
  .venv/bin/python -m accelerate.commands.launch \
    --num_processes 1 --mixed_precision bf16 \
    scripts/evaluation/profile_event80_training_phases.py \
    --method "$method" --trace "$RUN/$method.jsonl" \
    --config "$RUN/$method.yaml" >"$RUN/$method.log" 2>&1
  printf '[profile_done] method=%s epoch=%s\n' "$method" "$(date +%s)"
done

.venv/bin/python - "$RUN" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
phases = {
    "standard": (("model", 0, 12),),
    "ours": (("model", 0, 12), ("latent", 12, 24)),
    "dino": (("model", 0, 12),),
}
fields = (
    "profile_window_s", "model_forward_s", "backward_s", "support_visual_s",
    "support_projection_s", "dino_backbone_s", "optimizer_step_s", "unattributed_s",
    "peak_allocated_gib", "model_forward_calls", "backward_calls",
    "support_visual_calls", "support_projection_calls", "dino_backbone_calls",
)
for method, spans in phases.items():
    events = [json.loads(line) for line in (run / f"{method}.jsonl").read_text().splitlines()]
    for phase, start, end in spans:
        measured = events[start + 2:end]
        if len(measured) != end - start - 2:
            raise RuntimeError(f"Incomplete {method}/{phase}: {len(measured)} steady steps")
        row = {"method": method, "phase": phase, "measured_steps": len(measured)}
        for field in fields:
            values = [item[field] for item in measured]
            row[field] = round(statistics.median(values), 4)
        rows.append(row)
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
PY
touch "$RUN/complete"
printf '%s\n' "$RUN" > "$RUN_ROOT/latest_complete_path.txt"
