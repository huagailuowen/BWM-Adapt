#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb5-r10-e40
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=500G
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
TRAIN_ROOT=outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_original1000_tailc200m200_alllr003_newlr009_model300_3fric6action_stage1_8700_103424
CKPT=$TRAIN_ROOT/step-4000.safetensors
TABLE=$TRAIN_ROOT/step-4000.context_table.json
ORDER=$TRAIN_ROOT/curriculum_group_order.json
OUT_DIR=outputs/infer_push_box_matchedphysics5bg30fric_roi10x_alllr003_step4000_gt_stage1_stage2_x5fp32_10cases_grid_pca_${SLURM_JOB_ID}
PLAN=$OUT_DIR/selection.json
LOCAL_ROOT=/tmp/$USER/pb5_r10_step4000_eval_${SLURM_JOB_ID}
WAN_LOCAL=/tmp/$USER/TTT-Physics/models/Wan2.2-TI2V-5B
WAN_MARKER=$WAN_LOCAL/.bwm_stage_complete
LOCAL_CKPT=$LOCAL_ROOT/step-4000.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-4000.context_table.json
LOCAL_ACTIVE_TABLE=$LOCAL_ROOT/step-4000.active15.context_table.json

mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$(dirname "$WAN_LOCAL")" logs/slurm "$OUT_DIR/training_context_pca"
cp -a "$TRAIN_ROOT/pca/step4000/." "$OUT_DIR/training_context_pca/" 2>/dev/null || true
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1

(
  flock 9
  if [[ ! -f "$WAN_MARKER" ]]; then
    mkdir -p "$WAN_LOCAL"
    rsync -a models/Wan2.2-TI2V-5B/ "$WAN_LOCAL/"
    touch "$WAN_MARKER"
  fi
) 9>"${WAN_LOCAL}.lock"
rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"

python - "$META" "$LOCAL_TABLE" "$LOCAL_ACTIVE_TABLE" "$PLAN" "$ORDER" <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path

metadata_path, table_path, active_table_path, plan_path, order_path = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
active_ids = [int(v) for v in json.loads(order_path.read_text())["group_order"][:15]]
active_set = set(active_ids)
mu_by_group = {}
by_group_env = defaultdict(list)
for sample_index, row in enumerate(rows):
    gid = int(row["context_group_id"])
    if gid not in active_set:
        continue
    mu_by_group.setdefault(gid, float(row["physical_friction_mu"]))
    by_group_env[(gid, int(row["environment_index"]))].append((sample_index, row))

ordered = sorted(active_ids, key=mu_by_group.__getitem__)
positions = [round(i * (len(ordered) - 1) / 9) for i in range(10)]
selected_groups = [ordered[p] for p in positions]
selection = []
indices = []
for slot, gid in enumerate(selected_groups):
    environment_index = slot % 5
    target_action = 4 if slot < 5 else 6
    candidates = by_group_env[(gid, environment_index)]
    if not candidates:
        raise RuntimeError(f"No sample for group={gid}, background={environment_index}")
    sample_index, row = min(candidates, key=lambda item: abs(int(item[1]["action_id"]) - target_action))
    indices.append(sample_index)
    selection.append({
        "slot": slot,
        "sample_index": sample_index,
        "context_group_id": gid,
        "physical_friction_mu": float(row["physical_friction_mu"]),
        "environment_index": environment_index,
        "environment_id": row["environment_id"],
        "action_id": int(row["action_id"]),
        "action_amplitude": float(row["action_amplitude"]),
        "episode_index": int(row["episode_index"]),
        "start_frame": int(row["start_frame"]),
        "end_frame": int(row["end_frame"]),
    })

table = json.loads(table_path.read_text())
table["records"] = [r for r in table["records"] if int(round(float(r["friction_mu"]))) in active_set]
active_table_path.write_text(json.dumps(table, indent=2) + "\n")
plan_path.write_text(json.dumps({
    "policy": "10 active frictions spread over physical mu; two medium-action cases per each of five backgrounds",
    "active_context_group_ids": active_ids,
    "selected_indices": indices,
    "selection": selection,
}, indent=2) + "\n")
PY

mapfile -t PLAN_VALUES < <(python - "$PLAN" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
print(",".join(map(str,p["selected_indices"])))
print(",".join(map(str,p["active_context_group_ids"])))
PY
)
INDICES=${PLAN_VALUES[0]}
ACTIVE_IDS=${PLAN_VALUES[1]}

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
checkpoint=$CKPT
context_table=$TABLE
metadata=$META
dataset=$BASE
cases=10 active frictions across 5 backgrounds
stage1_context=matching learned context-table entry
stage2_initial_context=mean of 15 active training-time C entries
stage2_support=same chunk as query
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
EOF

STAGE1=$OUT_DIR/stage1_raw
STAGE2=$OUT_DIR/stage2_raw
COMPARE=$OUT_DIR/gt_stage1_stage2
mkdir -p "$STAGE1" "$STAGE2" "$COMPARE"

python scripts/infer.py \
  --config "$CONFIG" --model_paths "$WAN_LOCAL" --ckpt_path "$LOCAL_CKPT" \
  --physical_context_table_path "$LOCAL_TABLE" --output_path "$STAGE1" \
  --sample_indices "$INDICES" --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260822

python scripts/infer_stage2_ttt.py \
  --config "$CONFIG" --model_paths "$WAN_LOCAL" --ckpt_path "$LOCAL_CKPT" --stage2_ckpt_path "$LOCAL_CKPT" \
  --support_metadata_path "$META" --ttt_support_same_as_query --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" --ttt_context_table_path "$LOCAL_TABLE" \
  --ttt_context_active_values "$ACTIVE_IDS" --ttt_context_trajectory_path "$OUT_DIR/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT_DIR/context_trajectory_pca.svg" \
  --sample_indices "$INDICES" --output_path "$STAGE2" --comparison_output_path "$OUT_DIR/internal_comparisons_unused" \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260822

python scripts/make_gt_multi_pred_comparison.py \
  --metadata-path "$META" --dataset-base-path "$BASE" --pred "Stage1=$STAGE1" --pred "Stage2_TTT=$STAGE2" \
  --output-dir "$COMPARE" --indices "$INDICES" --output-suffix "_gt_stage1_stage2" \
  --width 224 --height 224 --fps 20 --quality 6

python scripts/make_gt_two_pred_10case_grid.py \
  --metadata-path "$META" --dataset-base-path "$BASE" \
  --prediction-dir-a "$STAGE1" --prediction-label-a "Stage1" \
  --prediction-dir-b "$STAGE2" --prediction-label-b "Stage2 TTT" \
  --indices "$INDICES" --output-path "$OUT_DIR/gt_stage1_stage2_grid_3x10.mp4" \
  --width 224 --height 224 --fps 20 --quality 6

find "$COMPARE" -maxdepth 1 -type f -name '*.mp4' -printf '%p\n' | sort > "$OUT_DIR/comparison_videos.txt"
printf '[complete] comparisons=%s output=%s\n' "$(wc -l < "$OUT_DIR/comparison_videos.txt")" "$OUT_DIR"
