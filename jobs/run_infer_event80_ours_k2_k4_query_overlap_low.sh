#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-ours-k24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/methods/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export PYTHONPATH="$REPO"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

: "${SUPPORT_SIZE:?Submit with SUPPORT_SIZE=2 or 4}"
case "$SUPPORT_SIZE" in 2|4) ;; *) echo "[fatal] SUPPORT_SIZE must be 2 or 4" >&2; exit 2 ;; esac
: "${SUPPORT_LOSS_REDUCTION:=mean}"
case "$SUPPORT_LOSS_REDUCTION" in
  mean|sum) ;;
  *) echo "[fatal] SUPPORT_LOSS_REDUCTION must be mean or sum" >&2; exit 2 ;;
esac

TRAIN_CONFIG=configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml
CKPT=outputs/curc32r65ib2-nc015_88823/step-7272.safetensors
TABLE=outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json
META=data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine
FORMAL_ROOT=results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1
K1_MANIFEST=$FORMAL_ROOT/protocol/support_query_manifest.json
ACTIVE_TABLE_SOURCE=$FORMAL_ROOT/methods/ours_inner_schedule_ablation/proportional_60/step_7272/seed_20260708/active_context_table.json
if [[ "$SUPPORT_LOSS_REDUCTION" == sum ]]; then
  BENCHMARK=results/pushbox_friction_event80/event80_k2_k4_sum_support_loss_frozen_k1_query_overlap_diagnostic_v1
else
  BENCHMARK=results/pushbox_friction_event80/event80_k2_k4_frozen_k1_query_overlap_diagnostic_v1
fi
PROTOCOL=$BENCHMARK/protocol
MANIFEST=$PROTOCOL/support_query_manifest_k${SUPPORT_SIZE}.json
OUT=$BENCHMARK/methods/ours/k${SUPPORT_SIZE}/step_7272/seed_20260708
SUPPORT_META=$OUT/support_metadata.jsonl
ACTIVE_TABLE=$OUT/active_context_table.json
TRANSFER=$OUT/transfer

mkdir -p "$PROTOCOL" "$OUT/support/raw" "$OUT/support/comparisons" "$TRANSFER/raw" \
  "$OUT/visualizations/grids" "$OUT/predictions" logs/methods
(
  flock 9
  if [[ ! -s "$PROTOCOL/support_query_manifest_k2.json" || ! -s "$PROTOCOL/support_query_manifest_k4.json" ]]; then
    .venv/bin/python scripts/evaluation/prepare_event80_ours_k2_k4_overlap_manifests.py \
      --metadata "$META" --k1-manifest "$K1_MANIFEST" --output-dir "$PROTOCOL"
  fi
) 9>"$PROTOCOL/.prepare.lock"

for required in "$TRAIN_CONFIG" "$CKPT" "$TABLE" "$META" "$MANIFEST" "$ACTIVE_TABLE_SOURCE"; do
  test -s "$required" || { echo "[fatal] missing $required" >&2; exit 3; }
done
cp -f "$ACTIVE_TABLE_SOURCE" "$ACTIVE_TABLE"

mapfile -t VALUES < <(.venv/bin/python - "$MANIFEST" "$META" "$SUPPORT_META" "$ACTIVE_TABLE" <<'PY'
import json, os, sys
from pathlib import Path
manifest_path, metadata_path, support_path, table_path = map(Path, sys.argv[1:])
manifest=json.loads(manifest_path.read_text())
metadata=[json.loads(x) for x in metadata_path.read_text().splitlines() if x.strip()]
envs=manifest['environments']
supports=[int(i) for e in envs for i in e['support_indices']]
rows=[metadata[i] for i in supports]
tmp=support_path.with_suffix(support_path.suffix+'.tmp')
tmp.write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows))
os.replace(tmp,support_path)
print(','.join(str(int(e['support_indices'][0])) for e in envs))
print(';'.join(f"{int(e['support_indices'][0])}:"+','.join(map(str,e['query_indices'])) for e in envs))
table=json.loads(table_path.read_text())
print(','.join(f"{float(r['friction_mu']):.10g}" for r in table['records']))
PY
)
SOURCES=${VALUES[0]}
TARGETS=${VALUES[1]}
ACTIVE=${VALUES[2]}

CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
LOCAL_CKPT=$CACHE/trained_ckpts/event80-ours-step7272.safetensors
mkdir -p "$MODEL" "$CACHE/trained_ckpts"
(
  flock 9
  if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then
    rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"
    touch "$MODEL/.copy_complete"
  fi
) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
(
  flock 8
  [[ -s "$LOCAL_CKPT" ]] || rsync -a "$CKPT" "$LOCAL_CKPT"
) 8>"$CACHE/trained_ckpts/event80-ours-step7272.lock"

if [[ ! -e "$OUT/rollouts.complete" ]]; then
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$TRAIN_CONFIG" --model_paths "$MODEL" --ckpt_path "$LOCAL_CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
    --stage2_ckpt_path "$LOCAL_CKPT" --support_metadata_path "$SUPPORT_META" \
    --support_count "$SUPPORT_SIZE" --ttt_support_gradient_accumulation \
    --ttt_support_loss_reduction "$SUPPORT_LOSS_REDUCTION" \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$ACTIVE_TABLE" --ttt_context_table_path "$ACTIVE_TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$OUT/context_trajectory_pca.svg" \
    --resume_context_trajectory --skip_existing \
    --sample_indices "$SOURCES" --output_path "$OUT/support/raw" \
    --comparison_output_path "$OUT/support/comparisons" \
    --ttt_transfer_targets_by_source "$TARGETS" \
    --ttt_transfer_output_path "$TRANSFER/raw" \
    --ttt_transfer_plan_output_path "$TRANSFER/transfer_plan.json" \
    --ttt_transfer_skip_existing \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708
  touch "$OUT/rollouts.complete"
fi

.venv/bin/python - "$OUT" "$MANIFEST" <<'PY'
import json, os, re, sys
from pathlib import Path
out, manifest_path = map(Path, sys.argv[1:])
wanted={int(i) for e in json.loads(manifest_path.read_text())['environments'] for i in e['query_indices']}
found=set()
for path in (out/'transfer/raw').rglob('sample*.mp4'):
    match=re.match(r'sample(\d+)_',path.name)
    if not match or int(match.group(1)) not in wanted: continue
    index=int(match.group(1)); found.add(index)
    dst=out/'predictions'/path.name
    if not dst.exists(): dst.symlink_to(os.path.relpath(path,dst.parent))
if found != wanted: raise RuntimeError(f'Missing query predictions: {sorted(wanted-found)}')
PY

.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$DATASET" \
  --transfer-plan "$TRANSFER/transfer_plan.json" --prediction-root "$TRANSFER/raw" \
  --output-dir "$OUT/visualizations/grids" --columns 5 --support-size "$SUPPORT_SIZE" \
  --width 224 --height 224 --fps 20 --quality 6 \
  --prediction-label "Ours K${SUPPORT_SIZE} query-overlap diagnostic"

.venv/bin/python - "$FORMAL_ROOT" "$BENCHMARK" "$OUT" "$SUPPORT_SIZE" <<'PY'
import sys
from pathlib import Path
import yaml
formal, benchmark, out = map(Path, sys.argv[1:4]); k=int(sys.argv[4])
cfg=yaml.safe_load((Path('configs/evaluation/event80/informative_support_complete_benchmark.yaml')).read_text())
cfg['benchmark_root']=str(benchmark)
cfg['protocol_path']=str(formal/'protocol/support_query_manifest.json')
cfg['output_root']=str(out/'metrics/complete_v1')
reduction='sum' if 'sum_support_loss' in str(benchmark) else 'mean'
method=(f'ours_k{k}_query_overlap' if reduction == 'mean'
        else f'ours_k{k}_sum_support_loss_query_overlap')
cfg['methods']={method:str(out.relative_to(benchmark))}
path=out/'metric_config.yaml'; path.write_text(yaml.safe_dump(cfg,sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$OUT/metric_config.yaml"
printf '%s\n' "$MANIFEST" > "$OUT/support_protocol.txt"
printf '%s\n' "$SUPPORT_LOSS_REDUCTION" > "$OUT/support_loss_reduction.txt"
touch "$OUT/inference.complete"
echo "[done] Event80 Ours K=$SUPPORT_SIZE support_loss=$SUPPORT_LOSS_REDUCTION query-overlap diagnostic output=$OUT"
