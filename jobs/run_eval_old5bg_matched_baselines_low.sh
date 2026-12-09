#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=pb5-baseline-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%j.out
#SBATCH --error=logs/methods/%x-%j.err
set -euo pipefail

ROOT=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
METHOD=${1:?Use pooled, lora, dinov2, or ttt_kqv}
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true

BENCH=results/pushbox_multibackground/old5bg_step4400_matched_current_friction_id5_ood5_k1_20260922
MANIFEST=$BENCH/protocol/support_query_manifest.json
META=data/push_box_bwm_matchedphysics5bg30fric10action_65_105_shared_friction30_20260819/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_various_env/libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine
MODEL=models/Wan2.2-TI2V-5B
SEED=20260825

case "$METHOD" in
  pooled|lora)
    TRAIN_CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_standard_pooled_roi10x_2gpu_24h.yaml
    CKPT=outputs/method_benchmarks/pushbox_matchedphysics30bg_active20/standard_pooled_roi10x/120090/checkpoints/step-5000.safetensors
    STEP=5000
    if [[ "$METHOD" == pooled ]]; then SLUG=standard_pooled_wm; else SLUG=lora_tta; fi
    ;;
  dinov2)
    TRAIN_CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_dinov2_concat_mlp_random_k1k2_roi10x_2gpu_24h.yaml
    CKPT=outputs/method_benchmarks/pushbox_matchedphysics30bg_active20/dinov2_concat_mlp_random_k1k2_roi10x/120091/checkpoints/step-6000.safetensors
    STEP=6000
    SLUG=dinov2_concat_mlp_random_k1k2
    ;;
  ttt_kqv)
    TRAIN_CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_ttt_kqv_prequential6_roi10x_2gpu_24h.yaml
    CKPT=outputs/method_benchmarks/pushbox_matchedphysics30bg_active20/ttt_kqv_prequential6_roi10x/120092/checkpoints/step-750.safetensors
    STEP=750
    SLUG=ttt_kqv
    ;;
  *) echo "[fatal] unsupported method: $METHOD" >&2; exit 2 ;;
esac

for path in "$MANIFEST" "$META" "$CKPT"; do
  [[ -s "$path" ]] || { echo "[fatal] missing $path" >&2; exit 3; }
done
OUT=$BENCH/methods/$SLUG/step_${STEP}/seed_${SEED}
if [[ -f "$OUT/evaluation.complete" ]]; then
  echo "[already complete] $OUT"
  exit 0
fi
mkdir -p "$OUT/predictions"

mapfile -t INDEX_LISTS < <(
  .venv/bin/python - "$MANIFEST" <<'PY'
import json, sys
environments = json.load(open(sys.argv[1]))['environments']
assert len(environments) == 10
assert all(len(row['support_indices']) == 1 and len(row['query_indices']) == 9 for row in environments)
print(','.join(str(index) for row in environments for index in row['support_indices']))
print(','.join(str(index) for row in environments for index in row['query_indices']))
PY
)
SUPPORTS=${INDEX_LISTS[0]}
QUERIES=${INDEX_LISTS[1]}

case "$METHOD" in
  pooled)
    .venv/bin/python scripts/infer.py \
      --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
      --dataset_base_path "$DATASET" --model_paths "$MODEL" --ckpt_path "$CKPT" \
      --sample_indices "$QUERIES" --output_path "$OUT/predictions" \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 \
      --seed "$SEED" --skip_existing
    ;;
  lora)
    .venv/bin/python scripts/methods/infer_lora_tta_event80.py \
      --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
      --dataset_base_path "$DATASET" --model_paths "$MODEL" --ckpt_path "$CKPT" \
      --support-plan-path "$MANIFEST" --sample-indices "$QUERIES" \
      --lora_rank 8 --lora_target_modules q,k,v,o --lora-alpha 8 \
      --lora-steps 50 --lora-learning-rate 1e-4 --lora-gradient-clip 1 \
      --adapter-seed 20260708 --output_path "$OUT/predictions" \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 \
      --seed "$SEED" --skip-existing
    ;;
  dinov2)
    EXTRACTED=$OUT/runtime_wan_${SLURM_JOB_ID}.safetensors
    trap 'rm -f -- "$EXTRACTED"' EXIT
    .venv/bin/python scripts/methods/infer_dinov2_event80.py \
      --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
      --dataset_base_path "$DATASET" --model_paths "$MODEL" \
      --dinov2_model_path /afs/ir/users/c/y/cyzhou05/TTT-Physics/checkpoints/dinov2-base \
      --dinov2_checkpoint_path "$CKPT" --wan_checkpoint_output "$EXTRACTED" \
      --support_indices "$SUPPORTS" --sample_indices "$QUERIES" \
      --expected_supports_per_environment 1 --output_path "$OUT/predictions" \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 \
      --seed "$SEED" --skip_existing
    ;;
  ttt_kqv)
    .venv/bin/python scripts/methods/infer_ttt_kqv_grouped.py \
      --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
      --dataset_base_path "$DATASET" --model_paths "$MODEL" \
      --ckpt_path ckpt/BLM/step-12000.safetensors --ttt_checkpoint_path "$CKPT" \
      --ttt_environment_key context_group_id --support_indices "$SUPPORTS" \
      --sample_indices "$QUERIES" --expected_supports_per_environment 1 \
      --output_path "$OUT/predictions" \
      --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 \
      --seed "$SEED" --skip_existing
    ;;
esac

.venv/bin/python scripts/evaluation/organize_grouped_transfer_outputs.py \
  --manifest "$MANIFEST" --flat-root "$OUT/predictions" --output-root "$OUT" \
  --method-slug "$SLUG"
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$DATASET" \
  --transfer-plan "$OUT/transfer/transfer_plan.json" \
  --prediction-root "$OUT/transfer/raw" --output-dir "$OUT/grids_support_plus_queries" \
  --width 224 --height 224 --fps 20 --quality 6 --columns 5 \
  --support-size 1 --prediction-label "$SLUG query"

.venv/bin/python - "$BENCH" "$OUT" "$STEP" "$SLUG" <<'PY'
import sys
from pathlib import Path
import yaml

bench, out, step, slug = map(Path, sys.argv[1:])
template = Path('configs/evaluation/multi_background_pushbox/old5bg_matched_current_friction_step4400.yaml')
config = yaml.safe_load(template.read_text())
config['output_root'] = str(bench / 'metrics' / f'{slug}_old5bg_step{step}')
config['methods'] = {str(slug): str(out.relative_to(bench))}
(out / 'benchmark_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py \
  --config "$OUT/benchmark_config.yaml"
printf '%s\n' "$CKPT" > "$OUT/source_checkpoint.txt"
touch "$OUT/evaluation.complete"
echo "[done] method=$SLUG output=$OUT"
