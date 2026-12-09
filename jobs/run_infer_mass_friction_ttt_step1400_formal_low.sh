#!/usr/bin/env bash
#SBATCH -A yejin
#SBATCH -p yejin-lo
#SBATCH --job-name=mf-ttt1400-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --output=logs/methods/%x-%j.out
#SBATCH --error=logs/methods/%x-%j.err
set -euo pipefail
cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CONFIG=configs/train/train_mass_friction100_active84_ttt_kqv_prequential6_detach3_4envpergpu_2gpu_24h.yaml
CKPT=outputs/method_benchmarks/joint_mass_friction/ttt_kqv_prequential6_detach3_4envpergpu/seed_20260719_job_119275/checkpoints/step-1400.safetensors
BENCH=results/mass_friction/joint100_grid_id5_ood5_k1_oracle_informative_support25_60_v1
OUT=$BENCH/methods/ttt_kqv_detach3/train_job_120094/step_1400/seed_20260720
META=data/mass_friction_joint100_bwm_full61_20260718/train.jsonl
DATASET=/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/mass-fric/libero_two_box_mass_friction_balanced100env_9action_900eps_lerobot_2026-07-18_hai-machine
mkdir -p "$OUT/predictions"
.venv/bin/python - "$BENCH" "$OUT" <<'PY'
import json,sys,yaml
from pathlib import Path
bench,out=map(Path,sys.argv[1:]); rows=[]
for domain in ('id','ood'):
 p=bench/'methods/ours/step_7172/seed_20260720'/f'{domain}_same_environment_other_actions/transfer_plan.json'
 for r in json.loads(p.read_text()):rows.append({**r,'domain':domain,'support_indices':[r['source_index']],'query_indices':r['target_indices']})
assert len(rows)==10 and sum(len(r['query_indices']) for r in rows)==80
(out/'input_support_query_manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
c=yaml.safe_load(Path('configs/evaluation/action_tasks/mass_friction_ours_step7172_id5ood5_informative_v1.yaml').read_text())
c['method_name']='ttt_kqv_detach3';c['output_dir']=str(out/'action_evaluation')
c['transfer_plans']=[{'path':str(out/'transfer'/f'transfer_plan_{d}.json'),'domain':d} for d in ('id','ood')]
(out/'evaluation.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
p=yaml.safe_load(Path('configs/evaluation/action_tasks/mass_friction_target_precision_v1.yaml').read_text())
p['methods']={'ours':p['methods']['ours'],'ttt_kqv_detach3':str(out/'action_evaluation')}
p['output_dir']=str(out/'action_target_precision')
(out/'action_candidates.yaml').write_text(yaml.safe_dump(p,sort_keys=False))
f=yaml.safe_load(Path('configs/evaluation/action_tasks/mass_friction_first_crossing_v1.yaml').read_text())
f['candidate_protocol_config']=str(out/'action_candidates.yaml');f['output_dir']=str(out/'action_first_crossing')
f['score_by_absolute_rank_error']={0:1.0,1:1.0}
(out/'first_crossing.yaml').write_text(yaml.safe_dump(f,sort_keys=False))
PY
mapfile -t INDICES < <(.venv/bin/python - "$OUT/input_support_query_manifest.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
for key in ('support_indices','query_indices'):print(','.join(str(i) for v in r for i in v[key]))
PY
)
CACHE=/tmp/$USER/bwm_shared_cache
MODEL=$CACHE/Wan2.2-TI2V-5B
BLM=$CACHE/ckpt/BLM/step-12000.safetensors
LOCAL=$CACHE/trained_ckpts/mf119275-ttt-step1400.safetensors
mkdir -p "$MODEL" "$(dirname "$BLM")" "$(dirname "$LOCAL")"
( flock 8; if [[ ! -f "$MODEL/.copy_complete" && ! -f "$MODEL/.bwm_stage_complete" ]]; then rsync -a models/Wan2.2-TI2V-5B/ "$MODEL/"; touch "$MODEL/.copy_complete"; fi ) 8>"$CACHE/Wan2.2-TI2V-5B.lock"
( flock 8; [[ -s "$BLM" ]] || rsync -a ckpt/BLM/step-12000.safetensors "$BLM"; ) 8>"$CACHE/ckpt.lock"
( flock 8; [[ -s "$LOCAL" ]] || rsync -a "$CKPT" "$LOCAL"; ) 8>"$CACHE/trained_ckpts/mf119275-ttt-step1400.lock"
.venv/bin/python scripts/methods/infer_ttt_kqv_grouped.py --config "$CONFIG" --dataset_metadata_path "$META" --dataset_base_path "$DATASET" --model_paths "$MODEL" --ckpt_path "$BLM" --ttt_checkpoint_path "$LOCAL" --ttt_environment_key friction_mu --support_indices "${INDICES[0]}" --sample_indices "${INDICES[1]}" --expected_supports_per_environment 1 --output_path "$OUT/predictions" --num_inference_steps 25 --cfg_scale 1 --fps 10 --quality 6 --seed 20260720 --skip_existing
.venv/bin/python scripts/evaluation/organize_grouped_transfer_outputs.py --manifest "$OUT/input_support_query_manifest.json" --flat-root "$OUT/predictions" --output-root "$OUT" --method-slug ttt_kqv_detach3
.venv/bin/python - "$OUT/transfer" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);rows=json.loads((p/'transfer_plan.json').read_text())
for d in ('id','ood'):(p/f'transfer_plan_{d}.json').write_text(json.dumps([r for r in rows if r['domain']==d],indent=2)+'\n')
PY
.venv/bin/python scripts/evaluation/compose_context_transfer_support_grids.py --metadata-path "$META" --dataset-root "$DATASET" --transfer-plan "$OUT/transfer/transfer_plan.json" --prediction-root "$OUT/transfer/raw" --output-dir "$OUT/grids_support_plus_queries" --width 224 --height 224 --fps 10 --quality 6 --columns 5 --support-size 1 --prediction-label 'TTT-KQV query'
.venv/bin/python scripts/evaluation/evaluate_sim_action_selection.py --config "$OUT/evaluation.yaml"
.venv/bin/python scripts/evaluation/evaluate_sim_transfer_metrics.py --config "$OUT/evaluation.yaml" --lpips --lpips-net alex --lpips-device cuda --lpips-batch-size 8
.venv/bin/python scripts/evaluation/rescore_mass_friction_first_crossing.py --config "$OUT/first_crossing.yaml"
printf '%s\n' "$CKPT" > "$OUT/source_checkpoint.txt"
touch "$OUT/evaluation.complete"
