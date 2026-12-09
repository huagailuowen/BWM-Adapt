#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb5-current-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err

set -euo pipefail

REPO=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh

CONFIG=configs/train/train_push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_4gpu_3fric6action_initial5_add5_original1000_tailc200m200_alllr003_newlr009_model300_stage1_8700.yaml
META=data/push_box_bwm_matchedphysics5bg30fric10action_65_105_shared_friction30_20260819/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_various_env/libero_plus_push_box_event80_matched_physics_5randombackground_30friction_10action_1500eps_adaptive_end_2026-08-19_hai-machine
TRAIN_ROOT=outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_resume4000_stage1_8700_104188
CKPT=$TRAIN_ROOT/step-4400.safetensors
TABLE=$TRAIN_ROOT/step-4400.context_table.json
ORDER=$TRAIN_ROOT/curriculum_group_order.json

OUT_DIR=results/pushbox_multibackground/old5bg_step4400_matched_current_friction_id5_ood5_k1_20260922
PROTOCOL=$OUT_DIR/protocol
PLAN=$PROTOCOL/support_query_manifest.json
METHOD_ROOT=$OUT_DIR/methods/ours/step_4400/seed_20260825
PREDICTIONS=$METHOD_ROOT/predictions
LOCAL_ROOT=/tmp/$USER/pb5_e44_k1grid_${SLURM_JOB_ID}
WAN_LOCAL=/tmp/$USER/TTT-Physics/models/Wan2.2-TI2V-5B
WAN_MARKER=$WAN_LOCAL/.bwm_stage_complete
CKPT_CACHE=/tmp/$USER/TTT-Physics/checkpoints/pb5_misresume104188_step4400.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-4400.context_table.json

mkdir -p "$PROTOCOL" "$PREDICTIONS" "$LOCAL_ROOT" "$(dirname "$WAN_LOCAL")" \
  "$(dirname "$CKPT_CACHE")" logs/slurm
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO:$REPO/scripts:$REPO/scripts/evaluation"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

if [[ ! -s "$PLAN" || ! -s "$PROTOCOL/indices.env" ]]; then
  python scripts/evaluation/select_5bg_matched_current_friction.py \
    --metadata-path "$META" \
    --dataset-root "$BASE" \
    --curriculum-order-path "$ORDER" \
    --output-dir "$PROTOCOL" \
    --active-count 15 --id-count 5 --ood-count 5 \
    --minimum-displacement 25 --maximum-displacement 60 \
    --endpoint-frames 5 --minimum-visible 3 --workers 8
fi
source "$PROTOCOL/indices.env"

(
  flock 9
  if [[ ! -f "$WAN_MARKER" ]]; then
    mkdir -p "$WAN_LOCAL"
    rsync -a models/Wan2.2-TI2V-5B/ "$WAN_LOCAL/"
    touch "$WAN_MARKER"
  fi
) 9>"${WAN_LOCAL}.lock"

(
  flock 9
  expected_size=$(stat -c '%s' "$CKPT")
  if [[ ! -s "$CKPT_CACHE" || $(stat -c '%s' "$CKPT_CACHE") != "$expected_size" ]]; then
    rm -f "$CKPT_CACHE"
    rsync -a "$CKPT" "$CKPT_CACHE"
  fi
) 9>"${CKPT_CACHE}.lock"
rsync -a "$TABLE" "$LOCAL_TABLE"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
checkpoint=$CKPT
context_table=$TABLE
metadata=$META
dataset=$BASE
protocol=$PLAN
id_groups=$ID_ENVIRONMENTS
ood_groups=$OOD_ENVIRONMENTS
support_selection=oracle_gt_endpoint_displacement_25_60px_closest_to_42.5px
support_size=1
support_query_disjoint=true
query_policy=remaining_9_actions_distributed_across_non_support_backgrounds
stage2_initial_context=mean_of_15_active_training_time_Z_entries
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
stage2_support_roi=main_camera_fixed_polygon_normalized_10x
EOF

python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$WAN_LOCAL" \
  --ckpt_path "$CKPT_CACHE" --stage2_ckpt_path "$CKPT_CACHE" \
  --dataset_metadata_path "$META" --support_metadata_path "$PROTOCOL/support_metadata.jsonl" \
  --stage2_group_keys context_group_id --support_count 1 \
  --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_support_gradient_accumulation --ttt_support_loss_reduction mean --ttt_context_active_values "$ACTIVE_CONTEXT_IDS" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_pca.svg" \
  --sample_indices "$ALL_QUERIES" --output_path "$PREDICTIONS" \
  --skip_existing --resume_context_trajectory \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260825

python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage2_TTT_K1=$PREDICTIONS" --output-dir "$METHOD_ROOT/visualizations/id" \
  --indices "$ID_QUERIES" --width 224 --height 224 --fps 20 --quality 6

python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --pred "Stage2_TTT_K1=$PREDICTIONS" --output-dir "$METHOD_ROOT/visualizations/ood" \
  --indices "$OOD_QUERIES" --width 224 --height 224 --fps 20 --quality 6

python scripts/evaluation/make_event80_method_grids.py \
  --benchmark-root "$OUT_DIR" --methods ours --workers 4 \
  --dataset-base-path "$BASE/hidden_straight_lerobot" \
  --start-frame 65 --end-frame 105 \
  --support-query-manifest "$PLAN" --overwrite

find "$METHOD_ROOT/visualizations/grids" -maxdepth 1 -type f -name '*.mp4' -printf '%p\n' \
  | sort > "$OUT_DIR/grid_videos.txt"
printf '[complete] grids=%s output=%s\n' "$(wc -l < "$OUT_DIR/grid_videos.txt")" "$OUT_DIR"

.venv/bin/python scripts/evaluation/evaluate_event80_benchmark.py --config configs/evaluation/multi_background_pushbox/old5bg_matched_current_friction_step4400.yaml
