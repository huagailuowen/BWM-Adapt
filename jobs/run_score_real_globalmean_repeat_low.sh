#!/usr/bin/env bash
#SBATCH --partition=yejin-lo
#SBATCH --account=yejin
#SBATCH --qos=yejin
#SBATCH --output=logs/methods/score-real-repeat-%A_%a.out
#SBATCH --error=logs/methods/score-real-repeat-%A_%a.err

set -euo pipefail

cd /hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt

tasks=(ball ball ball door door door)
ks=(2 2 4 4 4 4)
envs=(ball-1 ball-2 ball-2 door-3u door-3u-4d door-6u-8d)
i=${SLURM_ARRAY_TASK_ID:?}
task=${tasks[$i]}
k=${ks[$i]}
env=${envs[$i]}
out="results/support_number_analysis/real/globalmean_repeat_regressions_20260922/$task/k$k/$env"
config="$out/metrics_config.json"

if [[ ${MODE:?} == cpu ]]; then
    TASK="$task" OUT="$out" CONFIG="$config" .venv-real97-eval-20260909/bin/python - <<'PY'
import json
import os
from pathlib import Path

task = os.environ['TASK']
out = Path(os.environ['OUT'])
config = json.loads(Path(f'configs/evaluation/real97_{task}_simlr_globalmean_scores_20260922_v1.json').read_text())
config['output'] = str(out / 'metrics')
config['tasks'][task]['ours'] = str(out)
config['experiment'] = f'globalmean_repeat_regression_{task}_{out.parent.name}_{out.name}'
Path(os.environ['CONFIG']).write_text(json.dumps(config, indent=2) + '\n')

baseline = json.loads((Path(config['baseline_scores']) / 'manifest.json').read_text())
reference = [q for q in baseline['queries'] if q['task'] == task and q['row']['environment'] == out.name]
markers = {}
for marker in sorted((out / 'completed').glob('q*.json')):
    record = json.loads(marker.read_text())
    identity = record['row']['sample_id']
    if identity in markers:
        raise RuntimeError(f'Duplicate query: {identity}')
    markers[identity] = (record, marker)
if not reference or set(markers) != {q['row']['sample_id'] for q in reference}:
    raise RuntimeError('Single-environment factual query set differs from the baseline')
done = json.loads((out / 'inference_complete.json').read_text())
if done['queries'] != len(reference) or (done['model_step'], done['table_step']) != (6500, 6500):
    raise RuntimeError('Incomplete inference or unexpected checkpoint')
queries = []
for q in reference:
    record, marker = markers[q['row']['sample_id']]
    for field in ('environment', 'dataset_split', 'episode_index', 'action_level', 'video',
                  'action', 'start_frame', 'end_frame', 'native_frame_indices',
                  'evaluation_frame_indices', 'length'):
        if record['row'].get(field) != q['row'].get(field):
            raise RuntimeError(f'Factual query mismatch: {field}')
    paths = {'gt': record['paths']['gt'], 'ours_stage1': record['paths']['stage1'],
             'ours_stage2': record['paths']['stage2']}
    if not all(Path(path).is_file() for path in paths.values()):
        raise RuntimeError('Missing raw video for factual query')
    queries.append({**q, 'paths': paths, 'source_markers': {'ours': str(marker)}})
metrics = out / 'metrics'
metrics.mkdir(exist_ok=True)
manifest = {'config': config, 'queries': queries, 'methods': ['ours_stage1', 'ours_stage2'],
            'paired_gt_only': True,
            'checkpoint_steps': {task: {'ours_stage1': 6500, 'ours_stage2': 6500}},
            'fairness_note': 'Single-environment factual subset of the frozen baseline queries.'}
(metrics / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
PY
    CUDA_VISIBLE_DEVICES='' .venv-real97-eval-20260909/bin/python "scripts/evaluation/score_real97_${task}_simlr6500.py" \
        --config "$config" --mode cpu --workers 12
elif [[ $MODE == lpips ]]; then
    .venv/bin/python scripts/check_real97_cuda.py --expected 1
    .venv/bin/python "scripts/evaluation/score_real97_${task}_simlr6500.py" \
        --config "$config" --mode lpips
else
    printf 'Unknown MODE: %s\n' "$MODE" >&2
    exit 2
fi
