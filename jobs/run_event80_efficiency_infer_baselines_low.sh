#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-eff-base
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -uo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO" || exit 1
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN_ROOT="$REPO/results/efficiency_analysis/infer_baselines/job_${SLURM_JOB_ID}"
for marker in "$RUN_ROOT"/attempt_*/complete; do
  if [[ -f "$marker" ]]; then
    printf '[benchmark_already_complete] %s\n' "${marker%/complete}"
    exit 0
  fi
done
ATTEMPT="attempt_r${SLURM_RESTART_COUNT:-0}_$(date -u +%Y%m%dT%H%M%SZ)_${HOSTNAME}"
RUN="$RUN_ROOT/$ATTEMPT"
SCRATCH="/tmp/$USER/efficiency_infer_baselines_${SLURM_JOB_ID}_${ATTEMPT}"
CACHE="/tmp/$USER/bwm_shared_cache"
MODEL="$CACHE/Wan2.2-TI2V-5B"
BLM="$CACHE/BLM-step-12000.safetensors"
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
MANIFEST=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/protocol/support_query_manifest.json
POOLED_SOURCE=outputs/method_benchmarks/pushbox_friction_event80/standard_pooled_wm/seed_20260708/checkpoints/step-7849.safetensors
DINO_SOURCE=outputs/method_benchmarks/pushbox_friction_event80/dinov2_temporal_attention_k1_3envpergpu_job109236/checkpoints/step-5248.safetensors
TTT_SOURCE=outputs/method_benchmarks/pushbox_friction_event80/ttt_kqv_oneminute_uniform8_3envpergpu_job109313/checkpoints/step-2000.safetensors
mkdir -p "$RUN" "$SCRATCH" "$MODEL" "$CACHE/trained_ckpts" "$CACHE/extracted" logs/methods
for file in "$META" "$MANIFEST" "$POOLED_SOURCE" "$DINO_SOURCE" "$TTT_SOURCE"; do
  [[ -s "$file" ]] || { printf '[fatal] missing %s\n' "$file" >&2; exit 2; }
done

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
for entry in "standard:$POOLED_SOURCE" "dino:$DINO_SOURCE" "ttt:$TTT_SOURCE"; do
  method=${entry%%:*}
  source=${entry#*:}
  destination="$CACHE/trained_ckpts/event80-eff-$method-$(basename "$source")"
  (
    flock 9
    [[ -s "$destination" ]] || rsync -aL "$source" "$destination"
  ) 9>"$destination.lock" || exit 1
done

mapfile -t PLAN < <(.venv/bin/python - "$MANIFEST" <<'PY'
import json, sys
env = json.load(open(sys.argv[1]))["environments"][0]
print(",".join(map(str, env["support_indices"][:1])))
print(",".join(map(str, env["query_indices"][:5])))
PY
)
SUPPORT=${PLAN[0]}
QUERIES=${PLAN[1]}
COMMON=(--dataset_metadata_path "$META" --model_paths "$MODEL" --sample_indices "$QUERIES" --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708)
failures=0
for method in standard dino ttt; do
  checkpoint="$CACHE/trained_ckpts/event80-eff-$method-"
  case "$method" in
    standard)
      checkpoint="${checkpoint}step-7849.safetensors"
      config=configs/train/train_push_box_event80_active35_standard_pooled_wm_2gpu_24h.yaml
      extra=()
      ;;
    dino)
      checkpoint="${checkpoint}step-5248.safetensors"
      config=configs/train/train_push_box_event80_active35_dinov2_temporal_attention_k1_3envpergpu_2gpu_24h.yaml
      extra=(--support_indices "$SUPPORT" --dinov2_checkpoint_path "$checkpoint" --wan_checkpoint_output "$CACHE/extracted/event80-eff-dino-wan.safetensors" --expected_supports_per_environment 1)
      ;;
    ttt)
      checkpoint="${checkpoint}step-2000.safetensors"
      config=configs/train/train_push_box_event80_ttt_kqv_oneminute_uniform8_3envpergpu_2gpu_24h.yaml
      extra=(--support_indices "$SUPPORT" --ttt_checkpoint_path "$checkpoint")
      ;;
  esac
  mkdir -p "$SCRATCH/$method"
  printf '[benchmark_start] method=%s epoch=%s\n' "$method" "$(date +%s)"
  if .venv/bin/python scripts/evaluation/benchmark_event80_infer_entry.py \
    --method "$method" --trace "$RUN/$method.jsonl" -- \
    --config "$config" "${COMMON[@]}" \
    --ckpt_path "$([[ "$method" == standard ]] && printf '%s' "$checkpoint" || printf '%s' "$BLM")" \
    --output_path "$SCRATCH/$method" "${extra[@]}" \
    >"$RUN/$method.log" 2>&1; then
    printf '[benchmark_done] method=%s epoch=%s\n' "$method" "$(date +%s)"
  else
    printf '[benchmark_failed] method=%s epoch=%s\n' "$method" "$(date +%s)" >&2
    failures=$((failures + 1))
  fi
done

.venv/bin/python - "$RUN" <<'PY'
import csv, json, sys
from pathlib import Path
run = Path(sys.argv[1])
rows = []
for method in ("standard", "dino", "ttt"):
    path = run / f"{method}.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    for phase in sorted({row["phase"] for row in events}):
        phase_events = [row for row in events if row["phase"] == phase]
        rows.append({
            "method": method,
            "phase": phase,
            "calls": len(phase_events),
            "total_s": round(sum(row["duration_s"] for row in phase_events), 4),
            "peak_allocated_gib": round(max(row["max_allocated_bytes"] for row in phase_events) / 2**30, 4),
            "peak_reserved_gib": round(max(row["max_reserved_bytes"] for row in phase_events) / 2**30, 4),
        })
with (run / "summary.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=("method", "phase", "calls", "total_s", "peak_allocated_gib", "peak_reserved_gib"))
    writer.writeheader()
    writer.writerows(rows)
print(json.dumps(rows, indent=2))
PY
for method in standard dino ttt; do
  observed=$(.venv/bin/python - "$RUN/$method.jsonl" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
rows = [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []
print(sum(row["phase"] == "query_rollout" for row in rows))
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
