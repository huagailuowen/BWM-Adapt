#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-eff-infer
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=05:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -uo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO" || exit 1
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_ROOT="$REPO/results/efficiency_analysis/infer/job_${SLURM_JOB_ID}"
for marker in "$RUN_ROOT"/attempt_*/complete; do
  if [[ -f "$marker" ]]; then
    printf '[benchmark_already_complete] %s\n' "${marker%/complete}"
    exit 0
  fi
done
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$RUN_ROOT/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_infer_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
OURS="$CACHE/trained_ckpts/event80-ours-step7272.safetensors"
POOLED="$CACHE/trained_ckpts/event80-pooled-step7849.safetensors"
OURS_SOURCE=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
POOLED_SOURCE=outputs/method_benchmarks/pushbox_friction_event80/standard_pooled_wm/seed_20260708/checkpoints/step-7849.safetensors
TABLE_SOURCE=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/methods/ours_inner_schedule_ablation/proportional_60/step_7272/seed_20260708/active_context_table.json
MANIFEST=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/protocol/support_query_manifest.json
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE/trained_ckpts" logs/methods
printf '[benchmark_run] path=%s\n' "$RUN"

for file in "$OURS_SOURCE" "$POOLED_SOURCE" "$TABLE_SOURCE" "$MANIFEST" "$META"; do
  [[ -s "$file" ]] || { printf '[fatal] missing %s\n' "$file" >&2; exit 2; }
done
ACTIVE_TABLE="$RUN/active_context_table.json"
cp -f "$TABLE_SOURCE" "$ACTIVE_TABLE" || exit 2
mkdir -p "$SCRATCH/ours/support" "$SCRATCH/ours/queries" "$SCRATCH/lora/predictions"
(
  flock 9
  if [[ ! -e "$MODEL/.copy_complete" && ! -e "$MODEL/.bwm_stage_complete" ]]; then
    rsync -aL models/Wan2.2-TI2V-5B/ "$MODEL/" || exit 1
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock" || exit 1
(
  flock 9
  [[ -s "$OURS" ]] || rsync -aL "$OURS_SOURCE" "$OURS"
) 9>"$CACHE/trained_ckpts/event80-ours-step7272.lock" || exit 1
(
  flock 9
  [[ -s "$POOLED" ]] || rsync -aL "$POOLED_SOURCE" "$POOLED"
) 9>"$CACHE/trained_ckpts/event80-pooled-step7849.lock" || exit 1

mapfile -t PLAN < <(.venv/bin/python - "$MANIFEST" "$META" "$TABLE_SOURCE" "$RUN" <<'PY'
import json
import sys
from pathlib import Path

manifest_path, meta_path, table_path, run = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
env = dict(manifest["environments"][0])
env["query_indices"] = env["query_indices"][:5]
manifest["environments"] = [env]
(run / "support_query_plan.json").write_text(json.dumps(manifest, indent=2) + "\n")
support = int(env["support_indices"][0])
queries = [int(index) for index in env["query_indices"]]
metadata = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
(run / "support.jsonl").write_text(json.dumps(metadata[support]) + "\n")
table = json.loads(table_path.read_text())
print(str(support))
print(",".join(map(str, queries)))
print(f"{support}:" + ",".join(map(str, queries)))
print(",".join(f"{float(row['friction_mu']):.10g}" for row in table["records"]))
PY
)
SUPPORT=${PLAN[0]}
QUERIES=${PLAN[1]}
TRANSFER=${PLAN[2]}
ACTIVE=${PLAN[3]}
export PYTHONPATH="$REPO/results/efficiency_analysis/instrument:$REPO${PYTHONPATH:+:$PYTHONPATH}"

failures=0
export EFF_METHOD=ours
unset EFF_TRACE
printf '[benchmark_start] method=ours epoch=%s\n' "$(date +%s)"
if .venv/bin/python scripts/evaluation/benchmark_event80_infer_entry.py \
  --method ours --trace "$RUN/ours.jsonl" -- \
  --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml \
  --model_paths "$MODEL" --ckpt_path "$OURS" --stage2_ckpt_path "$OURS" \
  --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
  --support_metadata_path "$RUN/support.jsonl" --support_count 1 \
  --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$ACTIVE_TABLE" \
  --ttt_context_table_path "$ACTIVE_TABLE" --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$RUN/ours_context_trajectory.jsonl" \
  --sample_indices "$SUPPORT" --output_path "$SCRATCH/ours/support" \
  --ttt_transfer_targets_by_source "$TRANSFER" \
  --ttt_transfer_output_path "$SCRATCH/ours/queries" \
  --ttt_transfer_plan_output_path "$RUN/ours_transfer_plan.json" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708 \
  2>&1 | awk '{ print strftime("%s"), $0; fflush() }' > "$RUN/ours.log"; then
  printf '[benchmark_done] method=ours epoch=%s\n' "$(date +%s)"
else
  printf '[benchmark_failed] method=ours epoch=%s\n' "$(date +%s)" >&2
  failures=$((failures + 1))
fi

export EFF_METHOD=lora EFF_TRACE="$RUN/lora.jsonl"
printf '[benchmark_start] method=lora epoch=%s\n' "$(date +%s)"
if .venv/bin/python scripts/evaluation/benchmark_event80_infer_entry.py \
  --method lora --trace "$RUN/lora_rollout.jsonl" -- \
  --config configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml \
  --model_paths "$MODEL" --ckpt_path "$POOLED" \
  --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
  --support-plan-path "$RUN/support_query_plan.json" \
  --sample-indices "$QUERIES" --output_path "$SCRATCH/lora/predictions" \
  --lora_target_modules q,k,v,o \
  --lora_rank 8 --lora-steps 50 --lora-learning-rate 1e-4 \
  --lora-alpha 8 --lora-gradient-clip 1 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708 \
  2>&1 | awk '{ print strftime("%s"), $0; fflush() }' > "$RUN/lora.log"; then
  printf '[benchmark_done] method=lora epoch=%s\n' "$(date +%s)"
else
  printf '[benchmark_failed] method=lora epoch=%s\n' "$(date +%s)" >&2
  failures=$((failures + 1))
fi

.venv/bin/python - "$RUN" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
for method in ("ours", "lora"):
    path = run / f"{method}.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if not events:
        continue
    if method == "ours":
        timed = [row for row in events if row["phase"] == "support_adaptation"]
        steps = 40
        adaptation_s = sum(row["duration_s"] for row in timed)
        median_step_s = None
    else:
        timed = events
        steps = len(timed)
        adaptation_s = timed[-1]["end_s"] - timed[0]["start_s"]
        median_step_s = statistics.median(row["duration_s"] for row in timed)
    if not timed:
        continue
    rollout_path = path if method == "ours" else run / "lora_rollout.jsonl"
    rollout_events = [json.loads(line) for line in rollout_path.read_text().splitlines()] if rollout_path.exists() else []
    rollouts = [row for row in rollout_events if row["phase"] == "query_rollout"]
    query_rollouts = rollouts[1:] if method == "ours" else rollouts
    rows.append({
        "method": method,
        "adaptation_steps_configured_or_observed": steps,
        "timed_events": len(timed),
        "adaptation_s": round(adaptation_s, 4),
        "median_s_per_optimizer_step": None if median_step_s is None else round(median_step_s, 4),
        "peak_allocated_gib": round(max(row["max_allocated_bytes"] for row in timed) / 2**30, 4),
        "peak_reserved_gib": round(max(row["max_reserved_bytes"] for row in timed) / 2**30, 4),
        "queries_timed": len(query_rollouts),
        "generation_total_s": round(sum(row["duration_s"] for row in query_rollouts), 4),
        "generation_mean_s_per_query": round(statistics.mean(row["duration_s"] for row in query_rollouts), 4) if query_rollouts else None,
        "generation_peak_allocated_gib": round(max(row["max_allocated_bytes"] for row in query_rollouts) / 2**30, 4) if query_rollouts else None,
    })
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=(
        "method", "adaptation_steps_configured_or_observed", "timed_events", "adaptation_s",
        "median_s_per_optimizer_step", "peak_allocated_gib", "peak_reserved_gib",
        "queries_timed", "generation_total_s", "generation_mean_s_per_query", "generation_peak_allocated_gib",
    ))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
PY
for pair in ours:1 lora:50; do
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
for method in ours lora; do
  trace="$RUN/$method.jsonl"
  [[ "$method" == lora ]] && trace="$RUN/lora_rollout.jsonl"
  observed=$(.venv/bin/python - "$trace" "$method" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
events = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
count = sum(row["phase"] == "query_rollout" for row in events)
print(count - 1 if sys.argv[2] == "ours" and count else count)
PY
)
  if (( observed != 5 )); then
    printf '[benchmark_incomplete] method=%s query_rollouts=%s expected=5\n' "$method" "$observed" >&2
    failures=$((failures + 1))
  fi
done
if (( failures == 0 )); then
  touch "$RUN/complete"
  printf '%s\n' "$RUN" > "$RUN_ROOT/latest_complete_path.txt"
fi
exit "$failures"
