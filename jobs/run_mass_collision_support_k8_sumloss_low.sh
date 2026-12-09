#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=mc-k8-sum
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%j.out
#SBATCH --error=logs/methods/%x-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled

BASE=results/mass_collision/noleak_highmass2x_support_k1_k2_k4_all_model_predictions_v1/methods/ours_action8_highmass2x/k8/step_4300/seed_20260827
OUT=results/mass_collision/noleak_highmass2x_support_k8_sumloss_v1/methods/ours_action8_highmass2x/k8/step_4300/seed_20260827
META=data/mass_collision_noleak_all30_mainview_bwm_full61_20260828/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass/libero_two_box_collision_9speed_30mass_linear_theory_distance_noleak_270eps_lerobot_2026-08-27_hai-machine
CONFIG=configs/train/train_mass20of30_collision_noleak_mainview_full61_curriculum_c32_old_random_8action_highmass2x_stage1_4300.yaml
TRAIN=outputs/mass20of30_collision_noleak_mainview_c32_oldrandom_8action_highmass2x_s1_108592
CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
CKPT=$CACHE/trained_ckpts/mass-collision-highmass2x-action8-step4300.safetensors
TABLE=$CACHE/trained_ckpts/mass-collision-highmass2x-action8-step4300.context_table.json
mkdir -p "$MODEL" "$(dirname "$CKPT")" "$OUT/transfer/raw"

# Preserve the original K8 cohort and scorer; only the inner support reduction changes.
.venv/bin/python - "$BASE" "$OUT" <<'PY'
import json
from pathlib import Path
import sys
import yaml

base, out = map(Path, sys.argv[1:])
for name in ("manifest.json", "support_metadata.jsonl"):
    (out / name).write_bytes((base / name).read_bytes())
for name in ("action_evaluation.yaml", "video_evaluation.yaml"):
    config = yaml.safe_load((base / name).read_text())
    config["method_name"] = "ours_k8_sumloss"
    config["output_dir"] = str(config["output_dir"]).replace(str(base), str(out))
    for row in config["transfer_plans"]:
        row["path"] = str(row["path"]).replace(str(base), str(out))
    (out / name).write_text(yaml.safe_dump(config, sort_keys=False))
protocol = json.loads((base / "protocol.json").read_text())
protocol["support_loss_reduction"] = "sum"
protocol["reference_mean_output"] = str(base)
(out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
PY

( flock 9; if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"; touch "$MODEL/.copy_complete"; fi ) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
( flock 8; [[ -s "$CKPT" ]] || rsync -a "$TRAIN/step-4300.safetensors" "$CKPT"; [[ -s "$TABLE" ]] || rsync -a "$TRAIN/step-4300.context_table.json" "$TABLE"; ) 8>"$CACHE/trained_ckpts/mass-collision-highmass2x-action8-step4300.lock"
mapfile -t IDX < <(.venv/bin/python - "$OUT/manifest.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
print(','.join(str(row['source_index']) for row in rows))
print(';'.join(str(row['source_index'])+':'+','.join(map(str,row['all_action_indices'])) for row in rows))
print(','.join(map(str,sorted({float(json.loads(line)['friction_mu']) for line in open('data/mass_collision_noleak_original20_mainview_bwm_full61_20260827/train.jsonl') if line.strip()}))))
PY
)

.venv/bin/python scripts/infer_stage2_ttt.py \
  --ttt_support_loss_reduction sum --config "$CONFIG" --model_paths "$MODEL" \
  --ckpt_path "$CKPT" --stage2_ckpt_path "$CKPT" \
  --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
  --support_metadata_path "$OUT/support_metadata.jsonl" --support_count 8 \
  --ttt_support_gradient_accumulation --ttt_adapt_scope context --ttt_context_fp32 \
  --ttt_initial_context_table_path "$TABLE" --ttt_context_table_path "$TABLE" \
  --ttt_context_active_values "${IDX[2]}" \
  --ttt_context_trajectory_path "$OUT/context_trajectory.jsonl" \
  --ttt_context_pca_output_path "$OUT/context_trajectory_pca.svg" \
  --resume_context_trajectory --skip_existing --sample_indices "${IDX[0]}" \
  --output_path "$OUT/support_stage2" --comparison_output_path "$OUT/internal_comparisons_unused" \
  --ttt_transfer_targets_by_source "${IDX[1]}" \
  --ttt_transfer_output_path "$OUT/transfer/raw" \
  --ttt_transfer_plan_output_path "$OUT/transfer/transfer_plan.json" --ttt_transfer_skip_existing \
  --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
  --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
  --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
  --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
  --spatial_loss_mode none --num_inference_steps 25 --cfg_scale 1 --fps 20 --quality 6 --seed 20260827

.venv/bin/python - "$OUT" <<'PY'
from pathlib import Path
import json,sys
out=Path(sys.argv[1]); plan=json.loads((out/'manifest.json').read_text())
for mode in ('action','video','common'):
    rows=[{**row,'target_indices':row['common_query_indices'] if mode=='common' else row['all_action_indices']} for row in plan]
    (out/'transfer'/f'{mode}_plan.json').write_text(json.dumps(rows,indent=2)+'\n')
PY
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py \
  --metadata-path "$META" --dataset-root "$DATASET" \
  --transfer-plan "$OUT/transfer/common_plan.json" --prediction-root "$OUT/transfer/raw" \
  --output-dir "$OUT/grids_common_queries" --width 224 --height 224 --fps 20 --quality 6 \
  --columns 5 --support-size 8 --prediction-label 'Ours K=8 sum-loss'
.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$OUT/action_evaluation.yaml"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$OUT/video_evaluation.yaml" --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
touch "$OUT/complete"
