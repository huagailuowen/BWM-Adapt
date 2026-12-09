#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=mb-k12-all15
#SBATCH --array=0-2%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%A_%a.out
#SBATCH --error=logs/methods/%x-%A_%a.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true

VARIANTS=(
  k1_nearest_unbalanced_support_dense15_v1
  k2_bidirectional_near_balance_dense15_v1
  k2_nearest_unbalanced_plus_balanced_dense15_v1
)
SIZES=(1 2 2)
VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
K=${SIZES[$SLURM_ARRAY_TASK_ID]}
OUT=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_${VARIANT}/methods/ours/step_4300/seed_20260902
ALL=$OUT/all_actions_model_predictions
WORK=$ALL/support_completion
META=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_dense15_v1/protocol/combined_train_test.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass_balance/libero_mass_balance_workspace_random_30ratio_15support_450eps_combined_train20_test10_nominal_z_absolute_eef_lerobot_2026-09-02_hai-machine
CONFIG=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_stride2_curriculum_c32_old_random_stage1_4300.yaml
TRAIN=outputs/mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_c32_oldrandom_stage1_4300_118346
TRAIN_META=data/mass_balance_workspace_random_30ratio_train20_mainview_stride2_41f_20260902/train.jsonl
mkdir -p "$WORK/transfer/raw" "$ALL/transfer/raw" "$OUT/support_stage2"

mapfile -t INDEX < <(.venv/bin/python - "$OUT/transfer/transfer_plan.json" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
print(','.join(str(row['source_index']) for row in rows))
print(';'.join(f"{row['source_index']}:" + ','.join(map(str, row['support_indices'])) for row in rows))
PY
)
SOURCES=${INDEX[0]}
SUPPORT_TARGETS=${INDEX[1]}
NEED_SUPPORT=$(.venv/bin/python - "$OUT" <<'PY'
import json, re, sys
from pathlib import Path
out = Path(sys.argv[1])
rows = json.loads((out/'transfer/transfer_plan.json').read_text())
found = set()
for path in (out/'transfer/raw').glob('*/*.mp4'):
    source = re.search(r'source(\d+)', path.parent.name)
    sample = re.search(r'sample(\d+)_', path.name)
    if source and sample:
        found.add((int(source[1]), int(sample[1])))
print('yes' if any((int(row['source_index']), int(index)) not in found
    for row in rows for index in row['support_indices']) else 'no')
PY
)

if [[ "$NEED_SUPPORT" == yes ]]; then
  CACHE=/tmp/$USER/bwm_shared_cache
  MODEL=$CACHE/Wan2.2-TI2V-5B
  CKPT=$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.safetensors
  TABLE=$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.context_table.json
  mkdir -p "$MODEL" "$(dirname "$CKPT")"
  ( flock 9; if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"; touch "$MODEL/.copy_complete"; fi ) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
  ( flock 8; [[ -s "$CKPT" ]] || rsync -a "$TRAIN/step-4300.safetensors" "$CKPT"; [[ -s "$TABLE" ]] || rsync -a "$TRAIN/step-4300.context_table.json" "$TABLE"; ) 8>"$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.lock"
  ACTIVE=$(.venv/bin/python - "$TRAIN_META" <<'PY'
import json, sys
print(','.join(map(str, sorted({float(json.loads(line)['friction_mu']) for line in open(sys.argv[1]) if line.strip()}))))
PY
  )
  [[ -s "$WORK/context_trajectory.jsonl" ]] || cp "$OUT/context_trajectory.jsonl" "$WORK/context_trajectory.jsonl"
  if [[ "$K" == 1 ]]; then
    SUPPORT_META=$META
    SUPPORT_ARGS=(--ttt_support_same_as_query)
  else
    SUPPORT_META=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_${VARIANT}/protocol/support_metadata.jsonl
    SUPPORT_ARGS=(--support_count 2 --ttt_support_gradient_accumulation)
  fi
  .venv/bin/python scripts/infer_stage2_ttt.py \
    --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$CKPT" \
    --dataset_metadata_path "$META" --dataset_base_path "$DATASET" \
    --stage2_ckpt_path "$CKPT" --support_metadata_path "$SUPPORT_META" \
    "${SUPPORT_ARGS[@]}" --ttt_adapt_scope context --ttt_context_fp32 \
    --ttt_initial_context_table_path "$TABLE" --ttt_context_table_path "$TABLE" \
    --ttt_context_active_values "$ACTIVE" \
    --ttt_context_trajectory_path "$WORK/context_trajectory.jsonl" \
    --resume_context_trajectory --skip_existing \
    --sample_indices "$SOURCES" --output_path "$OUT/support_stage2" \
    --comparison_output_path "$WORK/internal_comparisons_unused" \
    --ttt_transfer_targets_by_source "$SUPPORT_TARGETS" \
    --ttt_transfer_output_path "$WORK/transfer/raw" \
    --ttt_transfer_plan_output_path "$WORK/transfer/transfer_plan.json" \
    --ttt_transfer_skip_existing \
    --stage2_inner_steps 40 --stage2_inner_lr 3.0 \
    --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' \
    --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 \
    --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 \
    --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260902
fi

.venv/bin/python - "$OUT" "$ALL" <<'PY'
import json, re, sys, yaml
from pathlib import Path
out, all_actions = map(Path, sys.argv[1:])
plan = json.loads((out/'transfer/transfer_plan.json').read_text())
found = {}
for source in (out/'transfer/raw', all_actions/'support_completion/transfer/raw'):
    for path in source.glob('*/*.mp4'):
        match_source = re.search(r'source(\d+)', path.parent.name)
        match_sample = re.search(r'sample(\d+)_', path.name)
        if match_source and match_sample:
            found[(int(match_source[1]), int(match_sample[1]))] = path
for row in plan:
    source = int(row['source_index'])
    indices = list(dict.fromkeys([*map(int, row['support_indices']), *map(int, row['target_indices'])]))
    if len(indices) != 15:
        raise RuntimeError(f'source={source}: expected 15 actions, got {len(indices)}')
    for index in indices:
        path = found[(source, index)]
        target = all_actions/'transfer/raw'/f'source{source:04d}_all_predictions'/path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(path.resolve())
    row['target_indices'] = indices
(all_actions/'transfer/transfer_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
reference = Path('results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k4_k2plus_random_unbalanced_balanced_dense15_v1/methods/ours/step_4300/seed_20260902/action_evaluation.yaml')
config = yaml.safe_load(reference.read_text())
config['support_size'] = len(plan[0]['support_indices'])
config['output_dir'] = str(all_actions/'action_evaluation')
config['transfer_plans'] = [{'path': str(all_actions/'transfer/transfer_plan.json'),
    'domain_by_source': {int(row['source_index']): row['domain'] for row in plan}}]
config['use_model_predictions_for_support'] = True
config['video_metrics_include_support_predictions'] = True
(all_actions/'metrics_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$ALL/metrics_config.yaml"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$ALL/metrics_config.yaml" --output-dir "$ALL/video_metrics" \
  --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
touch "$ALL/complete"
