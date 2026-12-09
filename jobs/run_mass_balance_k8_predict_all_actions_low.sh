#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=mb-k8-predall
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%j.out
#SBATCH --error=logs/methods/%x-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ROOT=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k8_k4plus_farthest4_dense15_v1
OUT=$ROOT/methods/ours/step_4300/seed_20260902
WORK=$OUT/support_predictions_completion
META=results/mass_balance/workspace_random_30ratio_noleak_id5_ood5_k1_dense15_v1/protocol/combined_train_test.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass_balance/libero_mass_balance_workspace_random_30ratio_15support_450eps_combined_train20_test10_nominal_z_absolute_eef_lerobot_2026-09-02_hai-machine
CONFIG=configs/train/train_mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_stride2_curriculum_c32_old_random_stage1_4300.yaml
TRAIN=outputs/mass_balance_workspace_random_30ratio_train20_mainview_4env8chunk_c32_oldrandom_stage1_4300_118346
mkdir -p "$WORK"
.venv/bin/python - "$OUT" "$WORK" <<'PY'
import json,sys,shutil
from pathlib import Path
out,work=map(Path,sys.argv[1:])
plan=json.loads((out/'transfer/transfer_plan.json').read_text())
rows=[json.loads(l) for l in (out/'context_trajectory.jsonl').read_text().splitlines() if l.strip()]
latest={}
for r in rows:latest[int(r['sample_index'])]=max(latest.get(int(r['sample_index']),-1),int(r['inner_step']))
assert len(plan)==10
for r in plan:
 assert latest.get(int(r['source_index']),-1)==40
 assert len(r['support_indices'])==8
if not (work/'context_trajectory.jsonl').exists():shutil.copy2(out/'context_trajectory.jsonl',work/'context_trajectory.jsonl')
(work/'indices.txt').write_text(','.join(str(r['source_index']) for r in plan)+'\n'+';'.join(str(r['source_index'])+':'+','.join(map(str,r['support_indices'])) for r in plan)+'\n')
PY
mapfile -t IDX < "$WORK/indices.txt"
CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
CKPT=$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.safetensors
TABLE=$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.context_table.json
mkdir -p "$MODEL" "$(dirname "$CKPT")"
( flock 9; if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"; touch "$MODEL/.copy_complete"; fi ) 9>"$CACHE/Wan2.2-TI2V-5B.lock"
( flock 8; [[ -s "$CKPT" ]] || rsync -a "$TRAIN/step-4300.safetensors" "$CKPT"; [[ -s "$TABLE" ]] || rsync -a "$TRAIN/step-4300.context_table.json" "$TABLE"; ) 8>"$CACHE/trained_ckpts/mass-balance-workspace-random30-ours-step4300.lock"
ACTIVE=$(.venv/bin/python - <<'PY'
import json
print(','.join(map(str,sorted({float(json.loads(l)['friction_mu']) for l in open('data/mass_balance_workspace_random_30ratio_train20_mainview_stride2_41f_20260902/train.jsonl') if l.strip()}))))
PY
)
.venv/bin/python scripts/infer_stage2_ttt.py --config "$CONFIG" --model_paths "$MODEL" --ckpt_path "$CKPT" --stage2_ckpt_path "$CKPT" --dataset_metadata_path "$META" --dataset_base_path "$DATASET" --support_metadata_path "$ROOT/protocol/support_metadata.jsonl" --support_count 8 --ttt_support_gradient_accumulation --ttt_adapt_scope context --ttt_context_fp32 --ttt_initial_context_table_path "$TABLE" --ttt_context_table_path "$TABLE" --ttt_context_active_values "$ACTIVE" --ttt_context_trajectory_path "$WORK/context_trajectory.jsonl" --resume_context_trajectory --skip_existing --sample_indices "${IDX[0]}" --output_path "$OUT/support_stage2" --comparison_output_path "$WORK/internal_comparisons_unused" --ttt_transfer_targets_by_source "${IDX[1]}" --ttt_transfer_output_path "$WORK/transfer/raw" --ttt_transfer_plan_output_path "$WORK/transfer/transfer_plan.json" --ttt_transfer_skip_existing --stage2_inner_steps 40 --stage2_inner_lr 3.0 --stage2_inner_lr_schedule '3.0:10,1.5:10,0.5:10,0.15:10' --stage2_inner_grad_clip 1.0 --stage2_context_reg_weight 0.001 --stage2_context_clamp_min 0.0 --stage2_context_clamp_max 1.0 --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260902
.venv/bin/python - "$OUT" "$WORK" <<'PY'
import json,sys,yaml,re
from pathlib import Path
out,work=map(Path,sys.argv[1:]); dest=out/'all_actions_model_predictions/transfer';(dest/'raw').mkdir(parents=True,exist_ok=True)
plan=json.loads((out/'transfer/transfer_plan.json').read_text());found={}
for source in [out/'transfer/raw',work/'transfer/raw']:
 for f in source.glob('*/*.mp4'):
  m=re.search(r'source(\d+)',f.parent.name);n=re.search(r'sample(\d+)_',f.name)
  if not m or not n:continue
  key=(int(m[1]),int(n[1]));found[key]=f
for r in plan:
 indices=list(dict.fromkeys([*r['support_indices'],*r['target_indices']]))
 assert len(indices)==15
 for i in indices:
  f=found[(int(r['source_index']),int(i))]
  target=dest/'raw'/f'source{int(r["source_index"]):04d}_all_predictions'/f.name
  target.parent.mkdir(parents=True,exist_ok=True)
  if not target.exists():target.symlink_to(f.resolve())
 r['target_indices']=indices
(dest/'transfer_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
c=yaml.safe_load((out/'action_evaluation.yaml').read_text())
c['output_dir']=str(out/'action_evaluation_predict_all_actions')
c['use_model_predictions_for_support']=True
c['video_metrics_include_support_predictions']=True
c['transfer_plans']=[{'path':str(dest/'transfer_plan.json'),'domain_by_source':{int(r['source_index']):r['domain'] for r in plan}}]
(out/'action_evaluation_predict_all_actions.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
PY
.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$OUT/action_evaluation_predict_all_actions.yaml"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py \
  --config "$OUT/action_evaluation_predict_all_actions.yaml" \
  --output-dir "$OUT/all_actions_model_predictions/video_metrics" \
  --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
touch "$WORK/complete"
