#!/usr/bin/env bash
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --job-name=ev80-near-k24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%1
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%A_%a.out
#SBATCH --error=logs/methods/%x-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled OMP_NUM_THREADS=4
KS=(2 4 1); K=${KS[$SLURM_ARRAY_TASK_ID]}
OUT=results/pushbox_friction_event80/event80_nearby_informative_support_k2_k4_mean_allpred_v1/methods/ours/k${K}/step_7272/seed_20260708
.venv/bin/python scripts/evaluation/prepare_event80_nearby_support.py --support-size "$K"
mapfile -t VALUES < <(.venv/bin/python - "$OUT/prepared.json" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
for key in ('sources','targets','active'):print(d[key])
PY
)
if [[ ! -f "$OUT/rollouts.complete" ]]; then
  CACHE=/tmp/$USER/bwm_shared_cache
  MODEL=$CACHE/Wan2.2-TI2V-5B
  CKPT=$CACHE/trained_ckpts/event80-ours-step7272.safetensors
  mkdir -p "$MODEL" "$CACHE/trained_ckpts"
  ( flock 9; if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"; touch "$MODEL/.copy_complete"; fi ) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
  ( flock 8; if [[ ! -s "$CKPT" ]]; then rsync -a outputs/curc32r65ib2-nc015_88823/step-7272.safetensors "$CKPT.partial"; mv "$CKPT.partial" "$CKPT"; fi ) 8>"$CACHE/trained_ckpts/event80-ours-step7272.lock"
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config configs/train/train_push_box_event_tap_segmented80_pushmotion41f_10chunk_curriculum_c32_random_stage1_15300.yaml \
    --model_paths "$MODEL" --ckpt_path "$CKPT" --stage2_ckpt_path "$CKPT" \
    --dataset_metadata_path data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl \
    --dataset_base_path /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine \
    --support_metadata_path "$OUT/support_metadata.jsonl" --support_count "$K" \
    --ttt_support_gradient_accumulation --ttt_support_loss_reduction mean \
    --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$OUT/active_context_table.json" --ttt_context_table_path "$OUT/active_context_table.json" \
    --ttt_context_active_values "${VALUES[2]}" --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$OUT/context_trajectory_pca.svg" --resume_context_trajectory --skip_existing \
    --sample_indices "${VALUES[0]}" --output_path "$OUT/support/raw" --comparison_output_path "$OUT/support/comparisons" \
    --ttt_transfer_targets_by_source "${VALUES[1]}" --ttt_transfer_output_path "$OUT/transfer/raw" \
    --ttt_transfer_plan_output_path "$OUT/transfer/transfer_plan.json" --ttt_transfer_skip_existing \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --spatial_loss_mode none --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260708
  touch "$OUT/rollouts.complete"
fi
.venv/bin/python - "$OUT" <<'PY'
import json,os,re,sys
from pathlib import Path
out=Path(sys.argv[1]);plans=json.loads((out/'all_actions_plan.json').read_text())
dest=out/'predictions';dest.mkdir(exist_ok=True)
for plan in plans:
    source=int(plan['source_index']);wanted=set(map(int,plan['target_indices']));found=set()
    for p in (out/'transfer/raw').glob(f'source{source:04d}_*/sample*.mp4'):
        match=re.match(r'sample(\d+)_',p.name)
        if not match or int(match[1]) not in wanted:continue
        found.add(int(match[1]));link=dest/p.name
        if not link.exists():link.symlink_to(os.path.relpath(p,link.parent))
    if found!=wanted:raise RuntimeError(f'Missing model predictions for source {source}: {wanted-found}')
PY
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl \
  --dataset-root /afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine \
  --transfer-plan "$OUT/all_actions_plan.json" --prediction-root "$OUT/transfer/raw" \
  --output-dir "$OUT/grids" --columns 5 --support-size "$K" --width 224 --height 224 --fps 20 --quality 6 --prediction-label "Ours K${K} nearby all model predictions"
.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config "$OUT/metric_config.yaml"
touch "$OUT/complete"
