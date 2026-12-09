#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb3e-shz-xfer
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=48
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --exclude=haic-hgx-7
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_push_box_various_env3x40_sharedfriction40_c32_random_4gpu_3fric6action_initial5_add5_model300_stage1_8300.yaml
META=data/push_box_bwm_various_env3x40_10action_65_105_shared_friction40_20260812/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_various_env/libero_plus_push_box_event_tap_segmented40_10action_3env_hidden_lerobot_A500_offset160_stop_2026-07-27_hai-machine
TRAIN_ROOT=outputs/push_box_various_env3x40_sharedfriction40_c32_random_initial5_add5_model300_3fric6action_stage1_8300_99462
CKPT=$TRAIN_ROOT/step-5900.safetensors
TABLE=$TRAIN_ROOT/step-6100.context_table.json
TRAIN_PCA=$TRAIN_ROOT/pca/step6100

OUT_DIR=outputs/infer_push_box_various_env3x40_sharedfriction_step5900_table6100_supportz_transfer_3mu_${SLURM_JOB_ID}
PLAN=$OUT_DIR/selection.json
PLAN_ENV=$OUT_DIR/selection.env
LOCAL_ROOT=/tmp/$USER/pb3e_sharedfriction_transfer_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-5900.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-6100.context_table.json
LOCAL_ACTIVE_TABLE=$LOCAL_ROOT/step-6100.active30.context_table.json

for required in "$CONFIG" "$META" "$CKPT" "$TABLE"; do
  [[ -s "$required" ]] || { echo "Missing required input: $required" >&2; exit 3; }
done

mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" "$OUT_DIR/training_time_pca" logs/slurm
trap 'find "$LOCAL_ROOT" -depth -delete 2>/dev/null || true' EXIT

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8

(
  flock 9
  if [[ ! -f "$LOCAL_MODEL/.copy_complete" ]]; then
    mkdir -p "$LOCAL_MODEL"
    rsync -a models/Wan2.2-TI2V-5B/ "$LOCAL_MODEL/"
    touch "$LOCAL_MODEL/.copy_complete"
  fi
) 9>"$SHARED_ROOT/Wan2.2-TI2V-5B.lock"

rsync -a "$CKPT" "$LOCAL_CKPT"
rsync -a "$TABLE" "$LOCAL_TABLE"
if [[ -d "$TRAIN_PCA" ]]; then
  cp -a "$TRAIN_PCA/." "$OUT_DIR/training_time_pca/"
fi

.venv/bin/python - "$META" "$LOCAL_TABLE" "$LOCAL_ACTIVE_TABLE" "$PLAN" "$PLAN_ENV" <<'PY'
import json
import shlex
import sys
from pathlib import Path

metadata_path, table_path, active_table_path, plan_path, env_path = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
active_ids = [0, 10, 20, 29, 39, 15, 5, 34, 24, 18, 22, 13, 26, 8, 31,
              3, 36, 19, 21, 17, 16, 23, 14, 25, 12, 27, 11, 28, 9, 30]
support_specs = [
    ("M08", 8, 0, 2),
    ("M20", 20, 0, 5),
    ("M34", 34, 0, 8),
]
target_actions = [0, 2, 4, 6, 9]

def select_one(mu_index, environment_index, action_id):
    matches = [
        index for index, row in enumerate(rows)
        if int(row["mu_index"]) == int(mu_index)
        and int(row["environment_index"]) == int(environment_index)
        and int(row["action_id"]) == int(action_id)
    ]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one row for mu={mu_index} env={environment_index} action={action_id}; "
            f"found {len(matches)}"
        )
    return matches[0]

plan = {
    "protocol": (
        "For each of three active low/mid/high friction groups, optimize one Z on a "
        "moderate-action support chunk from background 0, then freeze that Z and transfer "
        "it to five actions in each of all three visual backgrounds."
    ),
    "active_friction_indices": active_ids,
    "target_action_ids": target_actions,
    "groups": [],
}
shell_values = {
    "ACTIVE_IDS": ",".join(map(str, active_ids)),
}
all_supports = []
for label, mu_index, support_env, support_action in support_specs:
    support = select_one(mu_index, support_env, support_action)
    all_supports.append(support)
    targets_by_env = {
        env: [select_one(mu_index, env, action) for action in target_actions]
        for env in range(3)
    }
    targets = [index for env in range(3) for index in targets_by_env[env]]
    stage1_indices = list(dict.fromkeys([support] + targets))
    support_row = rows[support]
    plan["groups"].append(
        {
            "label": label,
            "friction_index": mu_index,
            "physical_friction_mu": float(support_row["physical_friction_mu"]),
            "support_index": support,
            "support_environment_index": support_env,
            "support_action_id": support_action,
            "support_action_amplitude": float(support_row["action_amplitude"]),
            "target_indices_by_environment": {
                str(env): values for env, values in targets_by_env.items()
            },
            "target_indices": targets,
        }
    )
    shell_values[f"{label}_MU"] = str(mu_index)
    shell_values[f"{label}_SUPPORT"] = str(support)
    shell_values[f"{label}_TARGETS"] = ",".join(map(str, targets))
    shell_values[f"{label}_STAGE1"] = ",".join(map(str, stage1_indices))
    shell_values[f"{label}_MAPPING"] = f"{support}:" + ",".join(map(str, targets))
    for env, values in targets_by_env.items():
        shell_values[f"{label}_ENV{env}"] = ",".join(map(str, values))

shell_values["ALL_SUPPORTS"] = ",".join(map(str, all_supports))
plan_path.write_text(json.dumps(plan, indent=2) + "\n")
with plan_path.with_suffix(".tsv").open("w") as handle:
    handle.write(
        "label\tfriction_index\tphysical_friction_mu\tsupport_index\t"
        "support_background\tsupport_action\tsupport_amplitude\ttarget_indices\n"
    )
    for item in plan["groups"]:
        handle.write(
            f"{item['label']}\t{item['friction_index']}\t{item['physical_friction_mu']}\t"
            f"{item['support_index']}\t{item['support_environment_index']}\t"
            f"{item['support_action_id']}\t{item['support_action_amplitude']}\t"
            f"{','.join(map(str, item['target_indices']))}\n"
        )
env_path.write_text(
    "".join(f"{key}={shlex.quote(value)}\n" for key, value in shell_values.items())
)

table = json.loads(table_path.read_text())
active_set = set(active_ids)
table["records"] = [
    record for record in table["records"]
    if int(round(float(record["friction_mu"]))) in active_set
]
active_table_path.write_text(json.dumps(table, indent=2) + "\n")
PY

# shellcheck disable=SC1090
source "$PLAN_ENV"

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
checkpoint=$CKPT
context_table=$TABLE
active_contexts=30
metadata=$META
dataset=$BASE
support_friction_indices=8,20,34
support_background=0
support_actions=2,5,8 respectively (increasing force with friction)
queries_per_friction=15 (3 backgrounds x 5 actions)
query_action_ids=0,2,4,6,9
stage1_context=matching learned training-time Z-table entry
stage2_initial_context=mean of 30 active training-time Z entries
stage2_adaptation=context-only fp32, one support chunk per friction
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_regularization=0.001
grid_layout=GT / Stage1 / Stage2-transfer rows, five action columns per background
EOF

run_group() {
  local gpu=$1
  local label=$2
  local mu=$3
  local support=$4
  local targets=$5
  local stage1_indices=$6
  local mapping=$7
  local env0=$8
  local env1=$9
  local env2=${10}
  local root=$OUT_DIR/${label,,}
  local stage1_raw=$root/stage1_raw
  local support_stage2=$root/support_stage2_raw
  local transfer_root=$root/transfer
  local source_dir
  printf -v source_dir 'source%04d_mu%.6f' "$support" "$mu"
  local transfer_raw=$transfer_root/raw/$source_dir
  mkdir -p "$root" "$stage1_raw" "$support_stage2" "$transfer_root/raw" \
    "$transfer_root/grids" "$root/support_comparison" "$root/query_comparisons" "$root/grids"

  echo "[group_start] gpu=$gpu label=$label mu=$mu support=$support targets=$targets"

  if [[ ! -f "$root/.stage1_done" ]]; then
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
      --config "$CONFIG" \
      --dataset_base_path "$BASE" \
      --dataset_metadata_path "$META" \
      --model_paths "$LOCAL_MODEL" \
      --ckpt_path "$LOCAL_CKPT" \
      --physical_context_table_path "$LOCAL_TABLE" \
      --output_path "$stage1_raw" \
      --sample_indices "$stage1_indices" \
      --num_inference_steps 25 \
      --cfg_scale 1 \
      --fps 20 \
      --quality 6 \
      --seed 20260815
    touch "$root/.stage1_done"
  fi

  if [[ ! -f "$root/.support_ttt_done" ]]; then
    : > "$root/context_trajectory.jsonl"
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
      --config "$CONFIG" \
      --dataset_base_path "$BASE" \
      --dataset_metadata_path "$META" \
      --model_paths "$LOCAL_MODEL" \
      --ckpt_path "$LOCAL_CKPT" \
      --stage2_ckpt_path "$LOCAL_CKPT" \
      --support_metadata_path "$META" \
      --ttt_support_same_as_query \
      --ttt_adapt_scope context \
      --ttt_context_fp32 \
      --ttt_initial_context_table_path "$LOCAL_ACTIVE_TABLE" \
      --ttt_context_table_path "$LOCAL_TABLE" \
      --ttt_context_active_values "$ACTIVE_IDS" \
      --ttt_context_trajectory_path "$root/context_trajectory.jsonl" \
      --ttt_context_pca_output_path "$root/context_trajectory_pca.svg" \
      --sample_indices "$support" \
      --output_path "$support_stage2" \
      --comparison_output_path "$root/internal_comparisons_unused" \
      --stage2_inner_steps 40 \
      --stage2_inner_lr 3.0 \
      --stage2_inner_lr_schedule "3.0:10,1.5:10,0.5:10,0.15:10" \
      --stage2_inner_grad_clip 1.0 \
      --stage2_context_reg_weight 0.001 \
      --stage2_context_clamp_min 0.0 \
      --stage2_context_clamp_max 1.0 \
      --num_inference_steps 25 \
      --cfg_scale 1 \
      --fps 20 \
      --quality 6 \
      --seed 20260815
    touch "$root/.support_ttt_done"
  fi

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1=$stage1_raw" \
    --pred "Stage2_TTT=$support_stage2" \
    --output-dir "$root/support_comparison" \
    --indices "$support" \
    --output-suffix "_support_gt_stage1_stage2" \
    --width 224 --height 224 --fps 20 --quality 6

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_context_transfer_grid.py \
    --config "$CONFIG" \
    --dataset_base_path "$BASE" \
    --dataset_metadata_path "$META" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --trajectory_path "$root/context_trajectory.jsonl" \
    --source_indices "$support" \
    --target_indices_by_source "$mapping" \
    --targets_per_source 15 \
    --raw_output_path "$transfer_root/raw" \
    --grid_output_path "$transfer_root/grids" \
    --plan_output_path "$transfer_root/transfer_plan.json" \
    --skip_existing \
    --parameter_label friction_index \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260815

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1=$stage1_raw" \
    --pred "Stage2_TTT=$transfer_raw" \
    --output-dir "$root/query_comparisons" \
    --indices "$targets" \
    --output-suffix "_gt_stage1_stage2_transfer" \
    --width 224 --height 224 --fps 20 --quality 6

  local env indices
  for env in 0 1 2; do
    case "$env" in
      0) indices=$env0 ;;
      1) indices=$env1 ;;
      2) indices=$env2 ;;
    esac
    CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_two_pred_10case_grid.py \
      --metadata-path "$META" \
      --dataset-base-path "$BASE" \
      --prediction-dir-a "$stage1_raw" \
      --prediction-label-a "Stage1" \
      --prediction-dir-b "$transfer_raw" \
      --prediction-label-b "Stage2 TTT" \
      --indices "$indices" \
      --output-path "$root/grids/${label,,}_env${env}_gt_stage1_stage2_3x5.mp4" \
      --width 224 --height 224 --fps 20 --quality 6
  done
  touch "$root/.group_done"
  echo "[group_done] label=$label"
}

run_group 0 M08 "$M08_MU" "$M08_SUPPORT" "$M08_TARGETS" "$M08_STAGE1" \
  "$M08_MAPPING" "$M08_ENV0" "$M08_ENV1" "$M08_ENV2" > "$OUT_DIR/m08.worker.log" 2>&1 &
pid0=$!
run_group 1 M20 "$M20_MU" "$M20_SUPPORT" "$M20_TARGETS" "$M20_STAGE1" \
  "$M20_MAPPING" "$M20_ENV0" "$M20_ENV1" "$M20_ENV2" > "$OUT_DIR/m20.worker.log" 2>&1 &
pid1=$!
run_group 2 M34 "$M34_MU" "$M34_SUPPORT" "$M34_TARGETS" "$M34_STAGE1" \
  "$M34_MAPPING" "$M34_ENV0" "$M34_ENV1" "$M34_ENV2" > "$OUT_DIR/m34.worker.log" 2>&1 &
pid2=$!

status=0
wait "$pid0" || status=$?
wait "$pid1" || status=$?
wait "$pid2" || status=$?
[[ "$status" -eq 0 ]] || { echo "One or more inference workers failed: status=$status" >&2; exit "$status"; }

cat "$OUT_DIR"/m*/context_trajectory.jsonl > "$OUT_DIR/context_trajectory_all.jsonl"
.venv/bin/python scripts/analyze_context_endpoints_active_pca.py \
  --table-path "$LOCAL_TABLE" \
  --trajectory-path "$OUT_DIR/context_trajectory_all.jsonl" \
  --active-frictions "$ACTIVE_IDS" \
  --id-indices "$ALL_SUPPORTS" \
  --output-svg "$OUT_DIR/inference_time_z_pca.svg" \
  --output-csv "$OUT_DIR/inference_time_z_endpoints.csv" \
  --title "Shared-friction Z: training-time table and inference-time endpoints"

find "$OUT_DIR" -path '*/support_comparison/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/support_comparison_videos.txt"
find "$OUT_DIR" -path '*/query_comparisons/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/query_comparison_videos.txt"
find "$OUT_DIR" -path '*/grids/*3x5.mp4' -printf '%p\n' | sort > "$OUT_DIR/grid_videos.txt"
find "$OUT_DIR" -path '*/transfer/raw/*.mp4' -printf '%p\n' | sort > "$OUT_DIR/stage2_transfer_raw_videos.txt"
echo "[summary] supports=$(wc -l < "$OUT_DIR/support_comparison_videos.txt") queries=$(wc -l < "$OUT_DIR/query_comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/grid_videos.txt") output=$OUT_DIR"
