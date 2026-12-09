#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-eff-k24
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err
set -uo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO" || exit 1
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN="$REPO/results/efficiency_analysis/support_k/ours_lora/job_${SLURM_JOB_ID}"
SCRATCH="/tmp/$USER/efficiency_ours_lora_k24_${SLURM_JOB_ID}"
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
for file in "$OURS_SOURCE" "$POOLED_SOURCE" "$TABLE_SOURCE" "$MANIFEST" "$META"; do
  [[ -s "$file" ]] || { printf '[fatal] missing %s\n' "$file" >&2; exit 2; }
done
cp "$TABLE_SOURCE" "$RUN/active_context_table.json" || exit 2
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
base_support = int(env["support_indices"][0])
queries = [int(index) for index in env["query_indices"][:5]]
supports = [base_support, 6, 7, 8]
if len(set(supports + queries)) != len(supports) + len(queries):
    raise ValueError("Support/query overlap")
metadata = [json.loads(line) for line in meta_path.read_text().splitlines() if line.strip()]
friction = float(metadata[base_support]["friction_mu"])
if any(float(metadata[index]["friction_mu"]) != friction for index in supports + queries):
    raise ValueError("Benchmark supports and queries do not share friction")
for k in (2, 4):
    directory = run / f"k{k}"
    directory.mkdir(parents=True, exist_ok=True)
    selected = supports[:k]
    plan = dict(manifest)
    plan_env = dict(env)
    plan_env["support_indices"] = selected
    plan_env["query_indices"] = queries
    plan["environments"] = [plan_env]
    plan["support_size"] = k
    (directory / "support_query_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    (directory / "support.jsonl").write_text(
        "\n".join(json.dumps(metadata[index]) for index in selected) + "\n"
    )
table = json.loads(table_path.read_text())
print(base_support)
print(",".join(map(str, queries)))
print(f"{base_support}:" + ",".join(map(str, queries)))
print(",".join(f"{float(row['friction_mu']):.10g}" for row in table["records"]))
PY
)
SUPPORT=${PLAN[0]}
QUERIES=${PLAN[1]}
TRANSFER=${PLAN[2]}
ACTIVE=${PLAN[3]}
export PYTHONPATH="$REPO/results/efficiency_analysis/instrument:$REPO${PYTHONPATH:+:$PYTHONPATH}"
failures=0

for K in 2 4; do
  DIR="$RUN/k$K"
  mkdir -p "$SCRATCH/k$K/ours/support" "$SCRATCH/k$K/ours/queries" "$SCRATCH/k$K/lora/predictions"
  export EFF_METHOD=ours
  unset EFF_TRACE
  printf '[benchmark_start] method=ours k=%s epoch=%s\n' "$K" "$(date +%s)"
  if .venv/bin/python scripts/evaluation/benchmark_event80_infer_entry.py \
    --method ours --trace "$DIR/ours.jsonl" -- \
    --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml \
    --model_paths "$MODEL" --ckpt_path "$OURS" --stage2_ckpt_path "$OURS" \
    --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
    --support_metadata_path "$DIR/support.jsonl" --support_count "$K" \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$RUN/active_context_table.json" \
    --ttt_context_table_path "$RUN/active_context_table.json" --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$DIR/ours_context_trajectory.jsonl" \
    --sample_indices "$SUPPORT" --output_path "$SCRATCH/k$K/ours/support" \
    --ttt_transfer_targets_by_source "$TRANSFER" \
    --ttt_transfer_output_path "$SCRATCH/k$K/ours/queries" \
    --ttt_transfer_plan_output_path "$DIR/ours_transfer_plan.json" \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708 \
    2>&1 | awk '{ print strftime("%s"), $0; fflush() }' > "$DIR/ours.log"; then
    printf '[benchmark_done] method=ours k=%s epoch=%s\n' "$K" "$(date +%s)"
  else
    printf '[benchmark_failed] method=ours k=%s\n' "$K" >&2
    failures=$((failures + 1))
  fi

  export EFF_METHOD=lora EFF_TRACE="$DIR/lora.jsonl"
  printf '[benchmark_start] method=lora k=%s epoch=%s\n' "$K" "$(date +%s)"
  if .venv/bin/python scripts/evaluation/benchmark_event80_infer_entry.py \
    --method lora --trace "$DIR/lora_rollout.jsonl" -- \
    --config configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml \
    --model_paths "$MODEL" --ckpt_path "$POOLED" \
    --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
    --support-plan-path "$DIR/support_query_plan.json" \
    --sample-indices "$QUERIES" --output_path "$SCRATCH/k$K/lora/predictions" \
    --lora_target_modules q,k,v,o \
    --lora_rank 8 --lora-steps 50 --lora-learning-rate 1e-4 \
    --lora-alpha 8 --lora-gradient-clip 1 \
    --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708 \
    2>&1 | awk '{ print strftime("%s"), $0; fflush() }' > "$DIR/lora.log"; then
    printf '[benchmark_done] method=lora k=%s epoch=%s\n' "$K" "$(date +%s)"
  else
    printf '[benchmark_failed] method=lora k=%s\n' "$K" >&2
    failures=$((failures + 1))
  fi
done

.venv/bin/python - "$RUN" <<'PY'
import csv
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = []
for k in (2, 4):
    directory = run / f"k{k}"
    for method in ("ours", "lora"):
        trace = directory / f"{method}.jsonl"
        events = [json.loads(line) for line in trace.read_text().splitlines()] if trace.exists() else []
        if method == "ours":
            timed = [row for row in events if row.get("phase") == "support_adaptation"]
            seconds = sum(row["duration_s"] for row in timed)
            steps = 40
        else:
            timed = events
            seconds = timed[-1]["end_s"] - timed[0]["start_s"] if timed else 0.0
            steps = len(timed)
        if not timed:
            continue
        rows.append({
            "method": method,
            "support_k": k,
            "adaptation_steps": steps,
            "adaptation_s": round(seconds, 4),
            "peak_allocated_gib": round(max(row["max_allocated_bytes"] for row in timed) / 2**30, 4),
            "peak_reserved_gib": round(max(row["max_reserved_bytes"] for row in timed) / 2**30, 4),
        })
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=(
        "method", "support_k", "adaptation_steps", "adaptation_s",
        "peak_allocated_gib", "peak_reserved_gib",
    ))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
if len(rows) != 4:
    raise RuntimeError(f"Expected four Ours/LoRA K=2/4 results, got {len(rows)}")
(run / "complete").touch()
PY
exit "$failures"
