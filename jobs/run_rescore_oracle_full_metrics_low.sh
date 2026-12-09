#!/usr/bin/env bash
#SBATCH --job-name=oracle-full-metrics
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.out
#SBATCH --error=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt/logs/slurm/%x-%j.err

set -euo pipefail
REPO=/hai/scratch/cyzhou05/projects/TTT-Physics/repos/BWM-Adapt
cd "$REPO"
source /afs/ir/users/c/y/cyzhou05/TTT-Physics/envs/activate_bwm.sh
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
MODE=${1:-full}
case "$MODE" in
  full|finalize) ;;
  *) printf 'Usage: %s [full|finalize]\n' "$0" >&2; exit 2 ;;
esac
ARCHIVE=outputs/archives/oracle_step6622_event80_64_104_and65_105_20261108.zip
if [[ -f "$ARCHIVE" && -f "$ARCHIVE.complete" ]]; then exit 0; fi
RUNS=(outputs/infer_event80_oracle_mu_z32_step6622_id5_ood5_frames64_104_20261107 outputs/infer_event80_oracle_mu_z32_step6622_id5_ood5_grid_20261107)
if [[ "$MODE" == full ]]; then nvidia-smi -L; fi
for RUN in "${RUNS[@]}"; do
  CONFIG=$RUN/protocol/evaluation_full_rerun_20261108.yaml
  ASSESSMENT=$RUN/assessment_full_rerun_20261108
  python - "$RUN" "$CONFIG" "$ASSESSMENT" <<'PY'
from pathlib import Path
import sys
import yaml
run, config_path, assessment = map(Path, sys.argv[1:])
config = yaml.safe_load((run / 'protocol/evaluation_config.yaml').read_text())
config['output_root'] = str(assessment.resolve())
config['metrics']['lpips'].update(enabled=True, network='alex', device='cuda', batch_size=8)
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
print(f'[rescore] source={run} output={assessment}', flush=True)
PY
  if [[ "$MODE" == full ]]; then
    python scripts/evaluation/evaluate_event80_benchmark.py --config "$CONFIG"
  fi
  python - "$RUN" "$ASSESSMENT" <<'PY'
from pathlib import Path
import csv
import json
import sys
import yaml
from scripts.evaluation.evaluate_event80_benchmark import action_statistics

run, assessment = map(Path, sys.argv[1:])
def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
def write_csv(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})

source_config = yaml.safe_load((run / 'protocol/evaluation_config.yaml').read_text())
metadata_path = Path(source_config['metadata_path'])
if not metadata_path.is_absolute():
    metadata_path = Path.cwd() / metadata_path
metadata = read_rows(metadata_path)
start, end = int(metadata[0]['start_frame']), int(metadata[0]['end_frame'])
window = f'{start}-{end}'
method = assessment / 'methods/oracle_mu_z32'
video = json.loads((method / 'video_object_summary.json').read_text())
action = json.loads((method / 'action_summary.json').read_text())
decisions = read_rows(method / 'action_decisions.jsonl')
environments = read_rows(method / 'video_object_per_environment.jsonl')
queries = read_rows(method / 'video_object_per_query.jsonl')
overall = dict(window=window, environment_count=video['environment_count'], query_count=video['query_count'], **video['overall'])
overall.update({'action_' + key: value for key, value in action['overall'].items()})
write_csv(assessment / 'full_metrics_overall.csv', [overall])
per_environment = []
for row in environments:
    record = dict(window=window, **row)
    stats = action_statistics([d for d in decisions if d['environment_id'] == row['environment_id']])
    record.update({'action_' + key: value for key, value in stats.items()})
    per_environment.append(record)
write_csv(assessment / 'full_metrics_per_environment.csv', per_environment)
per_domain = []
for domain in ('id', 'ood'):
    record = dict(window=window, domain=domain, **video['by_domain'][domain])
    record.update({'action_' + key: value for key, value in action['by_domain'][domain].items()})
    per_domain.append(record)
write_csv(assessment / 'full_metrics_per_domain.csv', per_domain)
write_csv(assessment / 'full_metrics_per_query.csv', [dict(window=window, **row) for row in queries])
write_csv(assessment / 'action_decisions.csv', decisions)
protocol_path = assessment / 'protocol.json'
protocol = json.loads(protocol_path.read_text())
protocol['ground_truth_window'] = f'metadata start_frame and length ({start}-{end} for this run)'
protocol['rescore_job_id'] = __import__('os').environ.get('SLURM_JOB_ID')
protocol_path.write_text(json.dumps(protocol, indent=2))
(assessment / '.full_metrics_complete').write_text('All original Event80 video/object/action metrics recomputed from existing predictions.\n')
print(json.dumps(overall, indent=2), flush=True)
PY
done
python - "$ARCHIVE" "${RUNS[@]}" <<'PY'
from pathlib import Path
import csv
import io
import json
import os
import sys
import zipfile

archive = Path(sys.argv[1])
runs = list(map(Path, sys.argv[2:]))
archive.parent.mkdir(parents=True, exist_ok=True)
temporary = archive.with_suffix('.zip.partial')
overall, inventory = [], []
for run in runs:
    assessment = run / 'assessment_full_rerun_20261108'
    if not (assessment / '.full_metrics_complete').is_file():
        raise RuntimeError(f'Missing complete rescore: {assessment}')
    with (assessment / 'full_metrics_overall.csv').open() as stream:
        overall.extend(csv.DictReader(stream))
    inventory.append(dict(directory=run.name, full_metrics_directory='assessment_full_rerun_20261108',
                          video_counts={sub: len(list((run / sub).glob('*.mp4'))) for sub in ('raw/predictions', 'comparisons', 'grids')}))
table = io.StringIO()
writer = csv.DictWriter(table, fieldnames=list(overall[0]))
writer.writeheader()
writer.writerows(overall)
with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as target:
    target.writestr('FULL_METRICS_COMPARISON.csv', table.getvalue())
    target.writestr('PACKAGE_CONTENTS.json', json.dumps(inventory, indent=2))
    target.writestr('ARCHIVE_INFO.txt',
        'Authoritative recomputed results: assessment_full_rerun_20261108 in each run. '
        'Full tables include main/wrist/multiview PSNR and SSIM, multiview AlexNet LPIPS, '
        'centroid ADE/FDE and normalized errors, missing-prediction rate, '
        'target success, exact-action agreement, regret, coverage and eligible counts. '
        'Per-query, per-environment, ID/OOD and overall CSVs are included. '
        'No videos were regenerated and original assessment folders remain intact. '
        'The original 65-105 visualization was incomplete; its raw videos and all numerical results are included.\n')
    for run in runs:
        for path in sorted(run.rglob('*')):
            if path.is_file():
                target.write(path, arcname=str(Path(run.name) / path.relative_to(run)),
                    compress_type=zipfile.ZIP_STORED if path.suffix == '.mp4' else zipfile.ZIP_DEFLATED,
                    compresslevel=1)
os.replace(temporary, archive)
Path(str(archive) + '.complete').write_text('Full-metric rescores and v2 archive complete.\n')
print(f'[archive] {archive.resolve()} bytes={archive.stat().st_size}', flush=True)
PY
