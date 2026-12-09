#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=pb30a20-ours-eval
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

CONFIG=configs/train/train_push_box_matchedphysics30bg_active20_ours_c32_roi10x_2gpu_24h.yaml
CKPT_SOURCE=outputs/pushbox_matchedphysics30bg_active20/ours_c32_roi10x_2gpu/120089/step-4400.safetensors
TABLE_SOURCE=outputs/pushbox_matchedphysics30bg_active20/ours_c32_roi10x_2gpu/120089/step-4400.context_table.json
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_various_env/libero_plus_push_box_event80_matched_physics_30background_pool_30friction_10action_random5per_pair_1500eps_adaptive_end_2026-09-03_hai-machine
BENCH=results/pushbox_multibackground/matchedphysics30bg_active20_id5_ood5_k1_oracle_informative_support25_60_v1
META=$BENCH/protocol/evaluation.jsonl
MANIFEST=$BENCH/protocol/support_query_manifest.json
OUT=$BENCH/methods/ours/step_4400/seed_20260903
for path in "$CKPT_SOURCE" "$TABLE_SOURCE" "$META" "$MANIFEST"; do
  test -s "$path" || { echo "[fatal] missing $path" >&2; exit 3; }
done
mkdir -p "$OUT/support_stage2" "$OUT/internal_comparisons_unused" "$OUT/transfer/raw" "$OUT/predictions"

mapfile -t INDEX_LISTS < <(
  .venv/bin/python - "$MANIFEST" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
print(','.join(str(row['source_index']) for row in rows))
print(';'.join(f"{row['source_index']}:"+','.join(map(str,row['query_indices'])) for row in rows))
PY
)
SOURCES=${INDEX_LISTS[0]}
TARGETS=${INDEX_LISTS[1]}
ACTIVE=$(seq -s, 0 19)

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
LOCAL_CKPT=$CACHE/trained_ckpts/pb30a20-ours-step4400.safetensors
LOCAL_TABLE=$CACHE/trained_ckpts/pb30a20-ours-step4400.context_table.json
mkdir -p "$MODEL" "$(dirname "$LOCAL_CKPT")"
(
  flock 8
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 8>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 7
  [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT_SOURCE" "$LOCAL_CKPT"
  [[ -s "$LOCAL_TABLE" ]] || rsync -a "$TABLE_SOURCE" "$LOCAL_TABLE"
) 7>"$CACHE/trained_ckpts/pb30a20-ours.lock"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --dataset_base_path "$DATASET" --dataset_metadata_path "$META" \
  --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" --support_count 1 --ttt_adapt_scope context \
  --ttt_context_fp32 --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT/context_trajectory_pca.svg" \
  --resume_context_trajectory --skip_existing --sample_indices "$SOURCES" \
  --output_path "$OUT/support_stage2" --comparison_output_path "$OUT/internal_comparisons_unused" \
  --ttt_transfer_targets_by_source "$TARGETS" --ttt_transfer_output_path "$OUT/transfer/raw" \
  --ttt_transfer_plan_output_path "$OUT/transfer/transfer_plan.json" --ttt_transfer_skip_existing \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260903

.venv/bin/python - "$OUT/transfer/transfer_plan.json" "$MANIFEST" "$OUT/predictions" <<'PY'
import json,os,sys
from pathlib import Path
plan_path,manifest_path,predictions=map(Path,sys.argv[1:])
manifest={int(row['source_index']):row for row in json.loads(manifest_path.read_text())}
plan=json.loads(plan_path.read_text())
for row in plan:
    protocol=manifest[int(row['source_index'])]
    row.update({key:protocol[key] for key in ('domain','support_indices','query_indices','target_indices','target_sample_ids','support_selection')})
temporary=plan_path.with_suffix('.json.tmp'); temporary.write_text(json.dumps(plan,indent=2)+'\n'); os.replace(temporary,plan_path)
predictions.mkdir(parents=True,exist_ok=True)
for path in (plan_path.parent/'raw').rglob('*.mp4'):
    destination=predictions/path.name
    if not destination.exists(): destination.symlink_to(path.resolve())
PY

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$DATASET" \
  --transfer-plan "$OUT/transfer/transfer_plan.json" --prediction-root "$OUT/transfer/raw" \
  --output-dir "$OUT/grids_support_plus_queries" --width 224 --height 224 \
  --fps 10 --quality 6 --columns 5 --support-size 1 --prediction-label "Ours query"

.venv/bin/python - "$BENCH" "$OUT" "$DATASET" "$META" <<'PY'
import sys,yaml
from pathlib import Path
bench,out,dataset,metadata=sys.argv[1:]
config={
 'schema_version':1,'benchmark_root':bench,'protocol_path':f'{bench}/protocol/protocol.json',
 'metadata_path':metadata,'metadata_index_mode':'row_order',
 'dataset_root':dataset,'output_root':f'{bench}/metrics/ours_step4400',
 'action_target_config':'configs/evaluation/action_targets/event80_pushbox_image_space.yaml',
 'tracker_type':'multi_background',
 'tracker':{'initial_x':118.0,'initial_y':103.0,'roi_x_min':77,'roi_x_max':167,
  'roi_y_min':88,'roi_y_max':216,'search_x_radius':25,'search_y_backward':10,
  'search_y_forward':30,'missing_search_y_forward':45,'minimum_contrast':0.025,
  'initial_contrast_ratio':0.30,'maximum_tracking_jump_px':55.0,'offscreen_min_y':185.0},
 'future_start_frame':1,'terminal_window':5,
 'metrics':{'global':['psnr','ssim'],'object':['centroid_ade','centroid_fde'],
            'lpips':{'enabled':True,'network':'alex','batch_size':8,'device':'cuda'}},
 'methods':{'ours':str(Path(out).relative_to(Path(bench)))},
}
p=Path(out)/'benchmark_config.yaml'; p.write_text(yaml.safe_dump(config,sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$OUT/benchmark_config.yaml"
printf '%s\n%s\n' "$CKPT_SOURCE" "$TABLE_SOURCE" > "$OUT/source_checkpoint.txt"
touch "$OUT/evaluation.complete"
echo "[done] output=$OUT"
