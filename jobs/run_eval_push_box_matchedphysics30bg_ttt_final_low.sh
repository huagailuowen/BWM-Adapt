#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=pb30a20-ttt-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=300G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err
set -euo pipefail

ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$ROOT"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export TORCH_HOME=/hai/scratch/cyzhou05/.cache/torch
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true

TRAIN_CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_ttt_kqv_prequential6_roi10x_2gpu_24h.yaml
TRAIN_CKPTS=outputs/method_benchmarks/pushbox_matchedphysics30bg_active20/ttt_kqv_prequential6_roi10x/120092/checkpoints
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_various_env/libero_plus_push_box_event80_matched_physics_30background_pool_30friction_10action_random5per_pair_1500eps_adaptive_end_2026-09-03_hai-machine
BENCH=results/pushbox_multibackground/matchedphysics30bg_active20_id5_ood5_k1_oracle_informative_support25_60_v1
PROTOCOL=$BENCH/protocol
META=$PROTOCOL/evaluation.jsonl
MANIFEST=$PROTOCOL/support_query_manifest.json

mkdir -p "$PROTOCOL" logs/methods
(
  flock 9
  if [[ ! -s "$META" || ! -s "$MANIFEST" ]]; then
    .venv/bin/python scripts/evaluation/prepare_matchedphysics30bg_formal_protocol.py \
      --dataset-root "$DATASET" --output-dir "$PROTOCOL"
  fi
) 9>"$PROTOCOL/.prepare.lock"

CKPT_SOURCE=$(find -L "$TRAIN_CKPTS" -maxdepth 1 -type f -name 'step-*.safetensors' -size +1G -printf '%p\n' | sort -V | tail -1)
test -s "$CKPT_SOURCE" || { echo "[fatal] no complete TTT checkpoint" >&2; exit 3; }
STEP=$(basename "$CKPT_SOURCE" .safetensors | sed 's/^step-//')
OUT=$BENCH/methods/ttt_kqv/train_job_120092/step_${STEP}/seed_20260903
mkdir -p "$OUT/predictions"

mapfile -t INDEX_LISTS < <(
  .venv/bin/python - "$MANIFEST" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
print(','.join(str(i) for row in rows for i in row['support_indices']))
print(','.join(str(i) for row in rows for i in row['query_indices']))
PY
)
SUPPORTS=${INDEX_LISTS[0]}
QUERIES=${INDEX_LISTS[1]}

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
BLM=$CACHE/ckpt/BLM/step-12000.safetensors
LOCAL_CKPT=$CACHE/trained_ckpts/pb30a20-ttt-step${STEP}.safetensors
mkdir -p "$MODEL" "$(dirname "$BLM")" "$(dirname "$LOCAL_CKPT")"
(
  flock 8
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 8>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 7
  [[ -s "$BLM" ]] || rsync -a ckpt/BLM/step-12000.safetensors "$BLM"
) 7>"$CACHE/ckpt.lock"
(
  flock 6
  [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
) 6>"$CACHE/trained_ckpts/pb30a20-ttt.lock"

.venv/bin/python scripts/methods/infer_ttt_kqv_grouped.py \
  --config "$TRAIN_CONFIG" --dataset_metadata_path "$META" \
  --dataset_base_path "$DATASET" --model_paths "$MODEL" --ckpt_path "$BLM" \
  --ttt_checkpoint_path "$LOCAL_CKPT" --ttt_environment_key context_group_id \
  --support_indices "$SUPPORTS" --sample_indices "$QUERIES" \
  --expected_supports_per_environment 1 --output_path "$OUT/predictions" \
  --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 \
  --seed 20260903 --skip_existing

.venv/bin/python scripts/evaluation/organize_grouped_transfer_outputs.py \
  --manifest "$MANIFEST" --flat-root "$OUT/predictions" --output-root "$OUT" \
  --method-slug ttt_kqv
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$DATASET" \
  --transfer-plan "$OUT/transfer/transfer_plan.json" \
  --prediction-root "$OUT/transfer/raw" --output-dir "$OUT/grids_support_plus_queries" \
  --width 224 --height 224 --fps 10 --quality 6 --columns 5 \
  --support-size 1 --prediction-label "TTT-KQV query"

.venv/bin/python - "$BENCH" "$OUT" "$STEP" "$DATASET" "$META" <<'PY'
import sys,yaml
from pathlib import Path
bench,out,step,dataset,metadata=sys.argv[1:]
config={
 'schema_version':1,'benchmark_root':bench,
 'protocol_path':f'{bench}/protocol/protocol.json','metadata_path':metadata,
 'metadata_index_mode':'row_order',
 'dataset_root':dataset,'output_root':f'{bench}/metrics/ttt_kqv_step{step}',
 'action_target_config':'configs/evaluation/action_targets/event80_pushbox_image_space.yaml',
 'tracker_type':'multi_background',
 'tracker':{'initial_x':118.0,'initial_y':103.0,'roi_x_min':77,'roi_x_max':167,
  'roi_y_min':88,'roi_y_max':216,'search_x_radius':25,'search_y_backward':10,
  'search_y_forward':30,'missing_search_y_forward':45,'minimum_contrast':0.025,
  'initial_contrast_ratio':0.30,'maximum_tracking_jump_px':55.0,'offscreen_min_y':185.0},
 'future_start_frame':1,'terminal_window':5,
 'metrics':{'global':['psnr','ssim'],'object':['centroid_ade','centroid_fde'],
            'lpips':{'enabled':True,'network':'alex','batch_size':8,'device':'cuda'}},
 'methods':{'ttt_kqv':str(Path(out).relative_to(Path(bench)))},
}
p=Path(out)/'benchmark_config.yaml'; p.write_text(yaml.safe_dump(config,sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py \
  --config "$OUT/benchmark_config.yaml"
printf '%s\n' "$CKPT_SOURCE" > "$OUT/source_checkpoint.txt"
touch "$OUT/evaluation.complete"
echo "[done] output=$OUT"
