#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-eff-train
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=03:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -uo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO" || exit 1
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_ROOT="$REPO/results/efficiency_analysis/train/job_${SLURM_JOB_ID}"
for marker in "$RUN_ROOT"/attempt_*/complete; do
  if [[ -f "$marker" ]]; then
    printf '[benchmark_already_complete] %s\n' "${marker%/complete}"
    exit 0
  fi
done
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$RUN_ROOT/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_train_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE" logs/methods
printf '[benchmark_run] path=%s\n' "$RUN"

(
  flock 9
  if [[ ! -e "$MODEL/.copy_complete" && ! -e "$MODEL/.bwm_stage_complete" ]]; then
    rsync -aL models/Wan2.2-TI2V-5B/ "$MODEL/" || exit 1
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock" || exit 1
(
  flock 9
  [[ -s "$BLM" ]] || rsync -aL ckpt/BLM/step-12000.safetensors "$BLM"
) 9>"$CACHE/BLM-step-12000.lock" || exit 1

.venv/bin/python - "$RUN" "$SCRATCH" "$MODEL" "$BLM" <<'PY'
import sys
from pathlib import Path
import yaml

run, scratch, model, blm = map(Path, sys.argv[1:])
sources = {
    "ours": "configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml",
    "ttt": "configs/train/train_push_box_event80_ttt_kqv_oneminute_uniform8_3envpergpu_2gpu_24h.yaml",
    "dino": "configs/train/train_push_box_event80_active35_dinov2_temporal_attention_k1_3envpergpu_2gpu_24h.yaml",
    "standard": "configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml",
}
for method, source in sources.items():
    cfg = yaml.safe_load(Path(source).read_text())
    cfg["model"]["model_paths"] = str(model)
    cfg["output"]["ckpt_path"] = str(blm)
    cfg["output"]["output_path"] = str(scratch / method / "checkpoints")
    cfg["output"]["save_steps"] = 10000
    cfg["output"]["checkpoint_save_minutes"] = 10000
    cfg["output"]["checkpoint_keep_last"] = 1
    if method == "ours":
        group = cfg["grouped_context_stage1"]
        group["grouped_context_friction_groups_per_update"] = 1
        group["grouped_context_actions_per_update"] = 6
        group["grouped_context_microbatches_per_update"] = 6
        group["grouped_context_structured_updates"] = 24
        group["grouped_context_curriculum_initial_model_steps"] = 12
        group["grouped_context_curriculum_new_context_steps"] = 12
        group["grouped_context_curriculum_all_context_steps"] = 12
        group["grouped_context_curriculum_model_steps"] = 12
    elif method == "ttt":
        cfg["ttt_kvb"]["ttt_sequence_length"] = 6
        cfg["ttt_kvb"]["ttt_environments_per_rank"] = 1
        cfg["ttt_kvb"]["ttt_max_updates"] = 12
    elif method == "dino":
        dino = cfg["dinov2_amortized_context"]
        dino["dinov2_support_k"] = 1
        dino["dinov2_environments_per_rank"] = 1
        dino["dinov2_queries_per_environment"] = 5
        dino["dinov2_max_updates"] = 12
    else:
        source_metadata = Path(cfg["dataset"]["dataset_metadata_path"])
        clips = source_metadata.read_text().splitlines()
        if len(clips) < 72:
            raise RuntimeError(f"Standard benchmark needs 72 clips, found {len(clips)}")
        subset = run / "standard_72_clips.jsonl"
        subset.write_text("\n".join(clips[:72]) + "\n")
        cfg["dataset"]["dataset_metadata_path"] = str(subset)
        cfg["training"]["batch_size"] = 6
        cfg["training"]["num_epochs"] = 1
    (run / f"{method}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY

export PYTHONPATH="$REPO/results/efficiency_analysis/instrument:$REPO${PYTHONPATH:+:$PYTHONPATH}"
failures=0
for method in ours ttt dino standard; do
  export EFF_METHOD="$method" EFF_TRACE="$RUN/${method}.jsonl"
  case "$method" in
    ours) entry=scripts/train_stage1_grouped_context.py ;;
    ttt) entry=scripts/methods/train_ttt_kvb_event80.py ;;
    dino) entry=scripts/methods/train_dinov2_event80.py ;;
    standard) entry=scripts/train.py ;;
  esac
  printf '[benchmark_start] method=%s epoch=%s\n' "$method" "$(date +%s)"
  if .venv/bin/python -m accelerate.commands.launch \
    --num_processes 1 --mixed_precision bf16 \
    "$entry" --config "$RUN/${method}.yaml"; then
    printf '[benchmark_done] method=%s epoch=%s\n' "$method" "$(date +%s)"
  else
    printf '[benchmark_failed] method=%s epoch=%s\n' "$method" "$(date +%s)" >&2
    failures=$((failures + 1))
  fi
done

.venv/bin/python - "$RUN" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
for method in ("ours", "ttt", "dino", "standard"):
    trace = run / f"{method}.jsonl"
    events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
    phases = (("model", events[:12]), ("new_context", events[12:])) if method == "ours" else (("all", events),)
    for phase, phase_events in phases:
        steady = phase_events[2:]
        if not steady:
            continue
        durations = [item["duration_s"] for item in steady]
        median = statistics.median(durations)
        rows.append({
            "method": method,
            "phase": phase,
            "warmup_steps": min(2, len(phase_events)),
            "measured_steps": len(steady),
            "median_s_per_step": round(median, 4),
            "p90_s_per_step": round(sorted(durations)[int(0.9 * (len(durations) - 1))], 4),
            "chunks_per_step": 6,
            "chunks_per_second": round(6 / median, 4),
            "peak_allocated_gib": round(max(item["max_allocated_bytes"] for item in steady) / 2**30, 4),
            "peak_reserved_gib": round(max(item["max_reserved_bytes"] for item in steady) / 2**30, 4),
        })
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=(
        "method", "phase", "warmup_steps", "measured_steps", "median_s_per_step",
        "p90_s_per_step", "chunks_per_step", "chunks_per_second",
        "peak_allocated_gib", "peak_reserved_gib",
    ))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
PY

for pair in ours:24 ttt:12 dino:12 standard:12; do
  method=${pair%%:*}
  required=${pair##*:}
  trace="$RUN/$method.jsonl"
  observed=0
  if [[ -f "$trace" ]]; then observed=$(wc -l < "$trace"); fi
  if (( observed < required )); then
    printf '[benchmark_incomplete] method=%s observed=%s required=%s\n' "$method" "$observed" "$required" >&2
    failures=$((failures + 1))
  fi
done
if (( failures == 0 )); then
  touch "$RUN/complete"
  printf '%s\n' "$RUN" > "$RUN_ROOT/latest_complete_path.txt"
fi
exit "$failures"
