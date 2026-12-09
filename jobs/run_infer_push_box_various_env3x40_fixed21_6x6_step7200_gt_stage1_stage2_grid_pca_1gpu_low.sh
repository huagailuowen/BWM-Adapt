#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb3e-f21-s72-e1
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=48
#SBATCH --mem=500G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail

REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"

CONFIG=configs/train/train_push_box_various_env3x40_10action_65_105_from_original_step6000_fixed_first3curr21_post_c200_m200_perrank6env6action_stage1_21000_4gpu.yaml
META=data/push_box_bwm_various_env3x40_10action_65_105_20260727/train.jsonl
BASE=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_various_env/libero_plus_push_box_event_tap_segmented40_10action_3env_hidden_lerobot_A500_offset160_stop_2026-07-27_hai-machine
TRAIN_ROOT=outputs/backup-push_box_various_env3x40_fixed21_step7200_from97909
CKPT=$TRAIN_ROOT/step-7200.safetensors
TABLE=$TRAIN_ROOT/step-7200.context_table.json
ORDER=$TRAIN_ROOT/curriculum_group_order.json
TRAIN_PCA=$TRAIN_ROOT/pca/7200

OUT_DIR=outputs/infer_push_box_various_env3x40_fixed21_6x6_step7200_gt_stage1_stage2_x5fp32_12each_grid_pca_${SLURM_JOB_ID}
PLAN=$OUT_DIR/selection.json
LOCAL_ROOT=/tmp/$USER/pb3e_fixed21_6x6_step7200_eval_${SLURM_JOB_ID}
SHARED_ROOT=/tmp/$USER/bwm_shared_cache
LOCAL_MODEL=$SHARED_ROOT/Wan2.2-TI2V-5B
LOCAL_CKPT=$LOCAL_ROOT/step-7200.safetensors
LOCAL_TABLE=$LOCAL_ROOT/step-7200.context_table.json
LOCAL_ACTIVE_TABLE=$LOCAL_ROOT/step-7200.active21.context_table.json

mkdir -p "$OUT_DIR" "$LOCAL_ROOT" "$SHARED_ROOT" logs/slurm "$OUT_DIR/training_context_pca"
if [[ -d "$TRAIN_PCA" ]]; then
  cp -a "$TRAIN_PCA/." "$OUT_DIR/training_context_pca/"
else
  printf '[note] optional training PCA directory is absent: %s\n' "$TRAIN_PCA"
fi

export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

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

.venv/bin/python - "$META" "$LOCAL_TABLE" "$LOCAL_ACTIVE_TABLE" "$PLAN" "$ORDER" <<'PY'
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

metadata_path, table_path, active_table_path, plan_path, order_path = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
active_ids = [int(group_id) for group_id in json.loads(order_path.read_text())["group_order"][:21]]
active_set = set(active_ids)
by_group = defaultdict(list)
group_meta = {}
for sample_index, row in enumerate(rows):
    group_id = int(row["context_group_id"])
    if group_id not in active_set:
        continue
    by_group[group_id].append(sample_index)
    group_meta.setdefault(
        group_id,
        {
            "environment_index": int(row["environment_index"]),
            "mu_index": int(row["mu_index"]),
            "physical_friction_mu": float(row["physical_friction_mu"]),
        },
    )

rng = random.Random(20260809)
indices_by_env = {}
selection = []
for environment_index in range(3):
    environment_groups = [
        group_id
        for group_id in active_ids
        if group_meta[group_id]["environment_index"] == environment_index
    ]
    if len(environment_groups) != 7:
        raise RuntimeError(
            f"Expected 7 active groups for environment {environment_index}, "
            f"found {len(environment_groups)}."
        )
    selected_groups = list(environment_groups)
    rng.shuffle(selected_groups)
    while len(selected_groups) < 12:
        selected_groups.append(rng.choice(environment_groups))

    selected_indices = []
    used_by_group = defaultdict(set)
    for group_id in selected_groups:
        candidates = [
            index for index in by_group[group_id]
            if int(rows[index]["action_id"]) not in used_by_group[group_id]
        ]
        candidates = candidates or by_group[group_id]
        sample_index = rng.choice(candidates)
        row = rows[sample_index]
        used_by_group[group_id].add(int(row["action_id"]))
        selected_indices.append(sample_index)
        selection.append(
            {
                "environment_index": environment_index,
                "sample_index": sample_index,
                "context_group_id": group_id,
                "mu_index": int(row["mu_index"]),
                "physical_friction_mu": float(row["physical_friction_mu"]),
                "action_id": int(row["action_id"]),
                "episode_index": int(row["episode_index"]),
                "start_frame": int(row["start_frame"]),
                "end_frame": int(row["end_frame"]),
            }
        )
    indices_by_env[str(environment_index)] = selected_indices

table = json.loads(table_path.read_text())
table["records"] = [
    record
    for record in table["records"]
    if int(round(float(record["friction_mu"]))) in active_set
]
active_table_path.write_text(json.dumps(table, indent=2) + "\n")

plan = {
    "seed": 20260809,
    "selection_policy": (
        "Per background: cover all 10 active friction groups, then add two "
        "different-action chunks from repeated active groups."
    ),
    "active_context_group_ids": active_ids,
    "indices_by_environment": indices_by_env,
    "selection": selection,
}
plan_path.write_text(json.dumps(plan, indent=2) + "\n")

with plan_path.with_suffix(".tsv").open("w") as handle:
    handle.write(
        "environment_index\tsample_index\tcontext_group_id\tmu_index\t"
        "physical_friction_mu\taction_id\tepisode_index\tstart_frame\tend_frame\n"
    )
    for item in selection:
        handle.write(
            "\t".join(
                str(item[key])
                for key in (
                    "environment_index", "sample_index", "context_group_id", "mu_index",
                    "physical_friction_mu", "action_id", "episode_index", "start_frame",
                    "end_frame",
                )
            )
            + "\n"
        )
PY

mapfile -t PLAN_VALUES < <(.venv/bin/python - "$PLAN" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1]))
for environment_index in range(3):
    print(",".join(map(str, plan["indices_by_environment"][str(environment_index)])))
print(",".join(map(str, plan["active_context_group_ids"])))
PY
)

ENV0_INDICES=${PLAN_VALUES[0]}
ENV1_INDICES=${PLAN_VALUES[1]}
ENV2_INDICES=${PLAN_VALUES[2]}
ACTIVE_IDS=${PLAN_VALUES[3]}

cat > "$OUT_DIR/evaluation_manifest.txt" <<EOF
checkpoint=$CKPT
context_table=$TABLE
active_initial_context_table=$LOCAL_ACTIVE_TABLE
metadata=$META
dataset=$BASE
cases_per_background=12
selection_seed=20260809
selection_policy=all 10 active friction groups per background plus two different-action repeats
stage1_context=matching learned context-table entry
stage2_initial_context=mean of 30 active training-time C entries
stage2_support=same chunk as query
stage2_schedule=3.0:10,1.5:10,0.5:10,0.15:10
stage2_context_dtype=fp32
stage2_context_regularization=0.001
grid=GT,Stage1,Stage2_TTT rows x first 10 selected cases
EOF

run_environment() {
  local gpu=$1
  local environment_index=$2
  local indices=$3
  local grid_indices
  grid_indices=$(cut -d, -f1-10 <<<"$indices")
  local env_root=$OUT_DIR/env${environment_index}
  local stage1_raw=$env_root/stage1_raw
  local stage2_raw=$env_root/stage2_raw
  local comparisons=$env_root/gt_stage1_stage2
  mkdir -p "$stage1_raw" "$stage2_raw" "$comparisons"

  echo "[environment] gpu=$gpu env=$environment_index indices=$indices"

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer.py \
    --config "$CONFIG" \
    --model_paths "$LOCAL_MODEL" \
    --ckpt_path "$LOCAL_CKPT" \
    --physical_context_table_path "$LOCAL_TABLE" \
    --output_path "$stage1_raw" \
    --sample_indices "$indices" \
    --num_inference_steps 25 \
    --cfg_scale 1 \
    --fps 20 \
    --quality 6 \
    --seed 20260809

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" \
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
    --ttt_context_trajectory_path "$env_root/context_trajectory.jsonl" \
    --ttt_context_pca_output_path "$env_root/context_trajectory_pca.svg" \
    --sample_indices "$indices" \
    --output_path "$stage2_raw" \
    --comparison_output_path "$env_root/internal_comparisons_unused" \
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
    --seed 20260809

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_multi_pred_comparison.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --pred "Stage1=$stage1_raw" \
    --pred "Stage2_TTT=$stage2_raw" \
    --output-dir "$comparisons" \
    --indices "$indices" \
    --output-suffix "_gt_stage1_stage2" \
    --width 224 \
    --height 224 \
    --fps 20 \
    --quality 6

  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python scripts/make_gt_two_pred_10case_grid.py \
    --metadata-path "$META" \
    --dataset-base-path "$BASE" \
    --prediction-dir-a "$stage1_raw" \
    --prediction-label-a "Stage1" \
    --prediction-dir-b "$stage2_raw" \
    --prediction-label-b "Stage2 TTT" \
    --indices "$grid_indices" \
    --output-path "$env_root/gt_stage1_stage2_grid_3x10.mp4" \
    --width 224 \
    --height 224 \
    --fps 20 \
    --quality 6

  find "$comparisons" -maxdepth 1 -type f -name '*.mp4' -printf '%p\n' \
    | sort > "$env_root/comparison_videos.txt"
  echo "[environment_done] env=$environment_index comparisons=$(wc -l < "$env_root/comparison_videos.txt")"
}

run_environment 0 0 "$ENV0_INDICES"
run_environment 0 1 "$ENV1_INDICES"
run_environment 0 2 "$ENV2_INDICES"

cat "$OUT_DIR"/env*/comparison_videos.txt > "$OUT_DIR/all_comparison_videos.txt"
find "$OUT_DIR" -maxdepth 2 -type f -name '*grid*.mp4' -printf '%p\n' \
  | sort > "$OUT_DIR/all_grid_videos.txt"
cat "$OUT_DIR"/env*/context_trajectory.jsonl > "$OUT_DIR/context_trajectory_all.jsonl"
echo "[summary] comparisons=$(wc -l < "$OUT_DIR/all_comparison_videos.txt") grids=$(wc -l < "$OUT_DIR/all_grid_videos.txt") output=$OUT_DIR"
