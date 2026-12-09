#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pnp-r6-eval
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=220G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

TRAIN_JOB=102573
TRAIN_OUT=outputs/pnp_machine20_position3_jointabs_stride3_c32_oldrandom_roi6x_initial4_add4_stage1_6500_${TRAIN_JOB}
CONFIG=configs/train/train_pnp_machine20_position3_jointabs_stride3_c32_oldrandom_roi6x_initial4_add4_stage1_6500.yaml
META=data/pnp_machine20_position3_jointabs_121raw_stride3_phase1_20260820/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pnp_various_machine_dynamics/libero_last_joint_source_state_action_bank_20machine_3position_10source_600eps_lerobot_2026-08-20_hai-machine
PLAN_META=${BASE}/meta/collection_plan_2026-08-20_hai-machine.json
OUT_DIR=outputs/infer_pnp_machine20_roi6x_latest_stage1_stage2_20machine_${SLURM_JOB_ID}
STAGE1_RAW=${OUT_DIR}/stage1_raw
STAGE2_RAW=${OUT_DIR}/stage2_raw
COMPARISONS=${OUT_DIR}/gt_stage1_stage2
LOCAL_ROOT=/tmp/${USER}/pnp_machine20_roi6x_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/${USER}/bwm_shared_cache
LOCAL_MODEL=${SHARED_ROOT}/Wan2.2-TI2V-5B
MODEL_LOCK=${SHARED_ROOT}/Wan2.2-TI2V-5B.lock
SEED=20260822
FPS=7

mkdir -p "$OUT_DIR" "$STAGE1_RAW" "$STAGE2_RAW" "$COMPARISONS" \
  "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm

mapfile -t PAIR < <(.venv/bin/python - "$TRAIN_OUT" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])
pairs = []
for model_path in root.glob("step-*.safetensors"):
    match = re.fullmatch(r"step-(\d+)\.safetensors", model_path.name)
    if match is None:
        continue
    step = int(match.group(1))
    table_path = root / f"step-{step}.context_table.json"
    if table_path.is_file():
        pairs.append((step, model_path, table_path))
if not pairs:
    raise SystemExit(f"No paired checkpoint/context table found in {root}")
step, model_path, table_path = max(pairs)
print(step)
print(model_path)
print(table_path)
PY
)

MODEL_STEP=${PAIR[0]}
CKPT=${PAIR[1]}
TABLE=${PAIR[2]}
LOCAL_CKPT=${LOCAL_ROOT}/$(basename "$CKPT")
LOCAL_TABLE=${LOCAL_ROOT}/$(basename "$TABLE")
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$MODEL_LOCK"

.venv/bin/python - "$META" "$OUT_DIR" <<'PY'
import json
import sys
from pathlib import Path

metadata_path = Path(sys.argv[1])
output_dir = Path(sys.argv[2])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
selected = []
for machine_index in range(20):
    matches = [
        index
        for index, row in enumerate(rows)
        if int(row["target_machine_index"]) == machine_index
        and int(row["grasp_position_index"]) == 1
        and int(row["candidate_action_index"]) == 5
        and row["sampling_kind"] == "phase1"
        and int(row["candidate_index"]) == 2
    ]
    if len(matches) != 1:
        raise RuntimeError(f"machine={machine_index} expected one evaluation row, got {matches}")
    sample_index = matches[0]
    row = rows[sample_index]
    selected.append(
        {
            "sample_index": sample_index,
            "machine_index": machine_index,
            "machine_id": row["target_machine_id"],
            "joint6_initial_offset_deg": row["joint6_initial_offset_deg"],
            "joint6_command_response_gain": row["joint6_command_response_gain"],
            "episode_index": row["episode_index"],
            "grasp_position_index": row["grasp_position_index"],
            "candidate_action_index": row["candidate_action_index"],
            "window": [row["start_frame"], row["end_frame"]],
        }
    )
output_dir.joinpath("sample_indices.txt").write_text(
    ",".join(str(item["sample_index"]) for item in selected) + "\n"
)
output_dir.joinpath("selection.json").write_text(
    json.dumps(selected, indent=2, sort_keys=True) + "\n"
)
PY

INDICES=$(tr -d '\n' < "$OUT_DIR/sample_indices.txt")
ACTIVE=$(seq -s, 0 19)

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
training_job=$TRAIN_JOB
training_output=$TRAIN_OUT
paired_step=$MODEL_STEP
checkpoint=$CKPT
context_table=$TABLE
dataset_metadata=$META
sample_policy=all 20 machine dynamics; center grasp position; action 5; phase1 candidate 2
views=0 external third-person,1 wrist
stage1_context=training-time machine-specific Z
stage2_initial_context=mean of all 20 training-time Z entries
stage2_support=query chunk itself
stage2_adapt_scope=context only fp32
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_regularization=0.001
stage2_context_clamp=-1,1
stage2_spatial_loss=fixed_polygon mean-normalized
stage2_spatial_loss_selected_views=0
stage2_spatial_loss_roi_weight=6
stage2_spatial_loss_source=640x640
stage2_spatial_loss_polygon=180,50;460,50;445,360;375,520;190,520;130,360
stage2_spatial_loss_external_roi_area_fraction=0.322815
stage2_spatial_loss_all_view_roi_area_fraction=0.161408
stage2_spatial_loss_equal_mse_total_share=0.535930
EOF

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

echo "[start] training_job=$TRAIN_JOB paired_step=$MODEL_STEP indices=$INDICES output=$OUT_DIR"
echo "[views] view0=external_roi6x view1=wrist_uniform"

.venv/bin/python scripts/infer.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" \
  --output_path "$STAGE1_RAW" \
  --sample_indices "$INDICES" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps "$FPS" \
  --quality 6 \
  --seed "$SEED"

.venv/bin/python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" \
  --model_paths "$LOCAL_MODEL" \
  --ckpt_path "$LOCAL_CKPT" \
  --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" \
  --ttt_support_same_as_query \
  --ttt_adapt_scope context \
  --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_TABLE" \
  --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_active_values "$ACTIVE" \
  --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_internal.svg" \
  --sample_indices "$INDICES" \
  --output_path "$STAGE2_RAW" \
  --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 \
  --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 \
  --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min -1.0 \
  --stage2_context_clamp_max 1.0 \
  --spatial_loss_mode fixed_polygon \
  --spatial_loss_roi_weight 6.0 \
  --spatial_loss_roi_view_indices "0" \
  --spatial_loss_roi_source_width 640 \
  --spatial_loss_roi_source_height 640 \
  --spatial_loss_roi_polygon "180,50;460,50;445,360;375,520;190,520;130,360" \
  --num_inference_steps 25 \
  --cfg_scale 1 \
  --fps "$FPS" \
  --quality 6 \
  --seed "$SEED"

.venv/bin/python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" \
  --dataset-base-path "$BASE" \
  --pred "Stage1_training_time_Z=$STAGE1_RAW" \
  --pred "Stage2_inference_time_TTT_ROI6x=$STAGE2_RAW" \
  --output-dir "$COMPARISONS" \
  --indices "$INDICES" \
  --width 224 \
  --height 224 \
  --fps "$FPS" \
  --quality 6 \
  --gt-resize-mode letterbox \
  --output-suffix "_gt_stage1_stage2_roi6x"

.venv/bin/python scripts/analyze_context_trajectory_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory.jsonl" \
  --active-frictions "$ACTIVE" \
  --id-indices "$INDICES" \
  --ood-indices "" \
  --output-svg "$OUT_DIR/training_table_and_inference_trajectory.svg" \
  --output-csv "$OUT_DIR/context_trajectory_summary.csv" \
  --parameter-label machine_index \
  --title "PnP machine dynamics: training-time Z and ROI6x inference-time adaptation"

.venv/bin/python scripts/plot_pnp_machine_context_pca.py \
  --table-path "$LOCAL_TABLE" \
  --collection-plan "$PLAN_META" \
  --output-prefix "$OUT_DIR/training_time_context_pca" \
  --title "PnP machine latent Z used for inference"

find "$COMPARISONS" -maxdepth 1 -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
echo "[summary] paired_step=$MODEL_STEP comparisons=$(wc -l < "$OUT_DIR/comparison_videos.txt") output=$OUT_DIR"
