#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=ev80-baseline-infer
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
: "${METHOD:?missing METHOD}"
: "${TRAIN_JOB_ID:?missing TRAIN_JOB_ID}"
: "${TRAIN_OUTPUT:?missing TRAIN_OUTPUT}"
: "${TRAIN_CONFIG:?missing TRAIN_CONFIG}"

MANIFEST=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/protocol/support_query_manifest.json
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
for required in "$MANIFEST" "$META" "$TRAIN_CONFIG"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done

FINAL_CKPT=$(find "$TRAIN_OUTPUT/checkpoints" -maxdepth 1 -type f -name '*.safetensors' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
test -n "$FINAL_CKPT" && test -s "$FINAL_CKPT" || { echo "[fatal] no completed checkpoint in $TRAIN_OUTPUT/checkpoints" >&2; exit 4; }

mapfile -t INDEX_LISTS < <(
  .venv/bin/python - "$MANIFEST" <<'PY'
import json, sys
value=json.load(open(sys.argv[1]))
envs=value["environments"]
print(",".join(str(x) for row in envs for x in row["support_indices"]))
print(",".join(str(x) for row in envs for x in row["query_indices"]))
PY
)
SUPPORTS=${INDEX_LISTS[0]}
QUERIES=${INDEX_LISTS[1]}

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
BLM=$CACHE/ckpt/BLM/step-12000.safetensors
LOCAL_CKPT=$CACHE/trained_ckpts/event80-$METHOD-train$TRAIN_JOB_ID.safetensors
mkdir -p "$MODEL" "$(dirname "$BLM")" "$CACHE/trained_ckpts" "$CACHE/extracted" logs/slurm
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 8
  if [[ ! -s "$BLM" ]]; then rsync -a ckpt/BLM/step-12000.safetensors "$BLM"; fi
) 8>"$CACHE/ckpt.lock"
(
  flock 7
  if [[ ! -s "$LOCAL_CKPT" ]]; then rsync -a "$FINAL_CKPT" "$LOCAL_CKPT"; fi
) 7>"$CACHE/trained_ckpts/event80-$METHOD-train$TRAIN_JOB_ID.lock"

BENCHMARK=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1
OUT=$BENCHMARK/methods/${METHOD}_repaired/train_job_$TRAIN_JOB_ID/seed_20260708
FLAT=$OUT/flat
mkdir -p "$FLAT"
COMMON=(--config "$TRAIN_CONFIG" --dataset_metadata_path "$META" --model_paths "$MODEL" --ckpt_path "$BLM" --sample_indices "$QUERIES" --support_indices "$SUPPORTS" --output_path "$FLAT" --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708 --skip_existing)

case "$METHOD" in
  dinov2_temporal_attention)
    .venv/bin/python scripts/methods/infer_dinov2_event80.py "${COMMON[@]}" \
      --dinov2_checkpoint_path "$LOCAL_CKPT" \
      --wan_checkpoint_output "$CACHE/extracted/event80-$METHOD-train$TRAIN_JOB_ID-wan.safetensors"
    ;;
  native_prefix_history)
    .venv/bin/python scripts/methods/infer_native_prefix_history_event80.py "${COMMON[@]}" \
      --num_frames 85 --num_history_frames 45 \
      --prefix_checkpoint_path "$LOCAL_CKPT" \
      --wan_checkpoint_output "$CACHE/extracted/event80-$METHOD-train$TRAIN_JOB_ID-wan.safetensors"
    ;;
  ttt_kqv_uniform8)
    .venv/bin/python scripts/methods/infer_ttt_kvb_oneminute_event80.py "${COMMON[@]}" \
      --ttt_checkpoint_path "$LOCAL_CKPT"
    ;;
  *) echo "[fatal] unsupported METHOD=$METHOD" >&2; exit 5 ;;
esac

.venv/bin/python scripts/evaluation/organize_event80_transfer_outputs.py \
  --support-query-manifest "$MANIFEST" --flat-root "$FLAT" \
  --output-root "$OUT" --method-slug "$METHOD"
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$DATASET" \
  --transfer-plan "$OUT/transfer/transfer_plan.json" \
  --prediction-root "$OUT/transfer/raw" \
  --output-dir "$OUT/transfer/grids_support_plus_queries" \
  --width 224 --height 224 --fps 20 --quality 6 --columns 5 \
  --support-size 1 --prediction-label "$METHOD query"
printf '%s\n' "$FINAL_CKPT" > "$OUT/source_checkpoint.txt"
echo "[done] method=$METHOD checkpoint=$FINAL_CKPT output=$OUT"
