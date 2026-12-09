#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH --job-name=pb5-zcart-0-21
#SBATCH -p yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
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
CKPT=outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_resume4000_stage1_8700_104188/step-4400.safetensors
SOURCE_Z=outputs/infer_push_box_matchedphysics5bg30fric_step4400_support_only_10fric_5bg_50z_122425/context_trajectory.jsonl
OUT=results/pushbox_multibackground/misresume_step4400_id5_ood5_k1_oracle_informative_support25_60_v1/qualitative/group0_group21_cartesian_v1
LOCAL_ROOT=/tmp/$USER/pb5_zcart_${SLURM_JOB_ID}
WAN_LOCAL=/tmp/$USER/TTT-Physics/models/Wan2.2-TI2V-5B
WAN_MARKER=$WAN_LOCAL/.bwm_stage_complete
CKPT_CACHE=/tmp/$USER/TTT-Physics/checkpoints/pb5_misresume104188_step4400.safetensors

for required in "$CONFIG" "$META" "$CKPT" "$SOURCE_Z"; do
  [[ -s "$required" ]] || { printf 'Missing input: %s\n' "$required" >&2; exit 3; }
done
mkdir -p "$OUT/raw" "$OUT/grids" "$LOCAL_ROOT" "$(dirname "$WAN_LOCAL")" logs/slurm
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8

# Copy only the final, already-adapted Z for each bg-0 support into this run.
# One fixed Z is reused for all 50 background/action queries in its group.
.venv/bin/python - "$META" "$SOURCE_Z" "$OUT" <<'PY'
import json
import shlex
import sys
from pathlib import Path

metadata_path, trajectory_path, output = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in metadata_path.open() if line.strip()]
latest = {}
for line in trajectory_path.open():
    row = json.loads(line)
    index = int(row["sample_index"])
    if index in (0, 215) and int(row["inner_step"]) > int(latest.get(index, {}).get("inner_step", -1)):
        latest[index] = row

groups = []
mappings = []
for group_id, source_index, split in ((0, 0, "ID"), (21, 215, "OOD")):
    if source_index not in latest or int(latest[source_index]["inner_step"]) != 40:
        raise RuntimeError(f"Missing 40-step reused Z for support {source_index}")
    if len(latest[source_index]["context_flat"]) != 32:
        raise RuntimeError(f"Wrong Z dimension for support {source_index}")
    source = rows[source_index]
    if int(source["context_group_id"]) != group_id or int(source["environment_index"]) != 0:
        raise RuntimeError(f"Wrong support metadata for group {group_id}")
    lookup = {}
    for index, row in enumerate(rows):
        if int(row["context_group_id"]) == group_id:
            key = (int(row["environment_index"]), int(row["action_id"]))
            if key in lookup:
                raise RuntimeError(f"Duplicate sample for group {group_id}: {key}")
            lookup[key] = index
    expected = {(bg, action) for bg in range(5) for action in range(10)}
    if set(lookup) != expected:
        raise RuntimeError(f"Incomplete 5x10 Cartesian product for group {group_id}")
    by_background = {str(bg): [lookup[(bg, action)] for action in range(10)] for bg in range(5)}
    targets = [index for bg in range(5) for index in by_background[str(bg)]]
    mappings.append(f"{source_index}:" + ",".join(map(str, targets)))
    groups.append({
        "group_id": group_id,
        "split": split,
        "friction_mu": float(source["physical_friction_mu"]),
        "support_index": source_index,
        "support_background": 0,
        "support_action": int(source["action_id"]),
        "reused_z_inner_step": 40,
        "target_indices_by_background": by_background,
        "target_count": len(targets),
    })

(output / "reused_z_final.jsonl").write_text(
    "".join(json.dumps(latest[index]) + "\n" for index in (0, 215)), encoding="utf-8"
)
(output / "cartesian_plan.json").write_text(
    json.dumps({
        "checkpoint": str(Path.cwd() / "outputs/push_box_matchedphysics5bg30fric_shared_c32_random_roi10x_agent_resume4000_stage1_8700_104188/step-4400.safetensors"),
        "reused_z_source": str(trajectory_path.resolve()),
        "z_policy": "one support-only 40-step Z per friction group; no adaptation during query generation",
        "query_policy": "all 5 backgrounds x all 10 actions; the support cell is included and identified",
        "groups": groups,
    }, indent=2) + "\n", encoding="utf-8"
)
(output / "target_mapping.env").write_text(
    "TARGET_MAPPING=" + shlex.quote(";".join(mappings)) + "\n", encoding="utf-8"
)
PY
source "$OUT/target_mapping.env"

(
  flock 9
  if [[ ! -f "$WAN_MARKER" ]]; then
    mkdir -p "$WAN_LOCAL"
    rsync -a models/Wan2.2-TI2V-5B/ "$WAN_LOCAL/"
    touch "$WAN_MARKER"
  fi
) 9>"${WAN_LOCAL}.lock"

# Read an existing checkpoint cache if complete; otherwise copy to this job's
# private scratch directory. Never replace the shared cache or source ckpt.
if [[ -s "$CKPT_CACHE" ]] && [[ $(stat -c '%s' "$CKPT_CACHE") == $(stat -c '%s' "$CKPT") ]]; then
  LOCAL_CKPT=$CKPT_CACHE
else
  LOCAL_CKPT=$LOCAL_ROOT/step-4400.safetensors
  rsync -a "$CKPT" "$LOCAL_CKPT"
fi

.venv/bin/python scripts/infer_context_transfer_grid.py \
  --config "$CONFIG" --model_paths "$WAN_LOCAL" --ckpt_path "$LOCAL_CKPT" \
  --dataset_base_path "$BASE" --dataset_metadata_path "$META" \
  --trajectory_path "$OUT/reused_z_final.jsonl" --source_indices 0,215 \
  --target_indices_by_source "$TARGET_MAPPING" \
  --raw_output_path "$OUT/raw" --grid_output_path "$OUT/grids" \
  --plan_output_path "$OUT/transfer_plan.json" --output_path "$OUT/raw" \
  --skip_grid --skip_existing \
  --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260825

# One GT/Ours 2x10 video per friction group and background, actions 0-9.
.venv/bin/python - "$META" "$BASE" "$OUT" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts"))
from infer_context_transfer_grid import _read_jsonl, _write_2x5_grid_video

metadata_path, base, output = map(Path, sys.argv[1:])
rows = _read_jsonl(metadata_path)
plan = json.loads((output / "cartesian_plan.json").read_text(encoding="utf-8"))
for group in plan["groups"]:
    source_index = int(group["support_index"])
    mu = float(group["friction_mu"])
    pred_dir = output / "raw" / f"source{source_index:04d}_mu{mu:.6f}"
    for background, targets in group["target_indices_by_background"].items():
        grid = output / "grids" / (
            f"group{group['group_id']:02d}_{group['split'].lower()}_"
            f"background{int(background)}_actions0-9_gt_vs_ours.mp4"
        )
        if grid.exists():
            continue
        _write_2x5_grid_video(
            metadata_rows=rows, dataset_base_path=base, source_index=source_index,
            target_indices=[int(index) for index in targets], pred_dir=pred_dir,
            output_path=grid, width=224, height=224, fps=20, quality=6,
            parameter_label="mu", condition_fields=(),
        )
        print(f"[grid] {grid}", flush=True)
PY

cat > "$OUT/README.md" <<EOF
# Group 0 / group 21 Cartesian qualitative

Ours, step 4400, seed 20260825. For each friction group, one previously adapted
support-only Z (40 inner steps) is frozen and reused for all 5 backgrounds x 10
actions. There is no test-time update during query generation. The 10 GT/Ours
2x10 videos are in \`grids/\`; individual model outputs are in \`raw/\`.

See \`cartesian_plan.json\` for exact sample indices. The original support cell
(group 0: background 0/action 0; group 21: background 0/action 5) is included
to complete the Cartesian product and must not be treated as a disjoint query.
EOF

printf '[complete] groups=2 queries=100 grids=10 output=%s\n' "$OUT"
