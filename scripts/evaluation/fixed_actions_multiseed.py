#!/usr/bin/env python3
"""Fixed-case multiseed evaluation with bounded Gaussian perturbations of mean Z."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation import event80_support_experiments as base
from scripts.evaluation.event80_fixed_actions_7300 import plot_contexts
from wan_video_action.evaluation.resume import guard_evaluation_root

SEEDS = (20261110, 20261111, 20261112, 20261113)
TRAIN = ROOT / 'outputs/friction80_fixed_actions_mainview_c32_2gpu_6e8a_active35_20261108'
PAIR = TRAIN / 'protected_checkpoints/step-12000'
REFERENCE = ROOT / 'outputs/infer_fixed_actions_main120_step12000_standard_id5_ood5'


def prepare(args):
    out = args.output_dir.resolve()
    reference = args.reference_dir.resolve()
    checkpoint = args.checkpoint.resolve()
    table_path = args.table.resolve()
    if out == reference or reference in out.parents:
        raise ValueError('Multiseed output must be separate from the completed reference')
    if args.seed is None or args.seed < 0 or not (0 < args.noise_std <= args.noise_limit):
        raise ValueError('Use a nonnegative seed and a positive bounded Gaussian standard deviation')
    if not (reference / '.evaluation_complete').is_file():
        raise ValueError('The reference evaluation must have completed')
    if not all(path.is_file() for path in (checkpoint, table_path, checkpoint.parent / '.complete')):
        raise FileNotFoundError('A complete permanent checkpoint/Z pair is required')
    if checkpoint.name != 'step-12000.safetensors' or table_path.name != 'step-12000.context_table.json':
        raise ValueError('This experiment requires the matched step12000 pair')
    source = json.loads((reference / 'protocol/experiment.json').read_text())
    if source['window'] != [65, 105] or source['arms'] != ['normal']:
        raise ValueError('Expected the completed standard K=1 protocol')
    selected_indices = getattr(args, 'mu_indices', None)
    if selected_indices:
        selected_indices = tuple(int(value) for value in selected_indices.split(','))
        available = {int(env['mu_index']): env for env in source['environments']}
        if len(set(selected_indices)) != len(selected_indices) or not set(selected_indices) <= set(available):
            raise ValueError('Requested environment subset has duplicates or unknown IDs')
        source['environments'] = [available[index] for index in selected_indices]
    if source['checkpoint'] != str(checkpoint) or source['matching_z_table'] != str(table_path):
        raise ValueError('Multiseed must use exactly the reference checkpoint and its Z table')
    guard_evaluation_root(out)
    marker = out / '.multiseed_protocol_ready'
    identity = dict(seed=args.seed, reference=str(reference), checkpoint=str(checkpoint),
                    table=str(table_path), noise_std=args.noise_std, noise_limit=args.noise_limit)
    initialization_seed = getattr(args, 'initialization_seed', None)
    if initialization_seed is not None:
        if initialization_seed < 0:
            raise ValueError('Initialization seed must be nonnegative')
        identity['initialization_seed'] = initialization_seed
    if selected_indices:
        identity['environment_mu_indices'] = list(selected_indices)
    if marker.is_file():
        if json.loads(marker.read_text()) != identity:
            raise ValueError('Existing output belongs to a different multiseed experiment')
        print(f'[reuse_multiseed_protocol] {out}', flush=True)
        return
    if out.exists() and any(out.glob('raw/**/*.mp4')):
        raise ValueError('Unmarked output contains videos; refuse to change its initialization')

    reference_records = json.loads((reference / 'protocol/active35.context_table.json').read_text())['records']
    records = json.loads(table_path.read_text())['records']
    mus = np.asarray([float(record['friction_mu']) for record in records])
    active, used = [], set()
    for record in reference_records:
        index = int(np.argmin(np.abs(mus - float(record['friction_mu']))))
        if abs(mus[index] - float(record['friction_mu'])) > 1e-6 or index in used:
            raise ValueError('Paired checkpoint does not match the reference active35 table')
        used.add(index)
        active.append(records[index])
    z = np.stack([np.asarray(record['context']).reshape(-1) for record in active])
    if z.shape != (35, 32) or not np.isfinite(z).all():
        raise ValueError(f'Invalid active35 Z table: {z.shape}')
    mean = z.mean(axis=0)
    noise_seed = args.seed if initialization_seed is None else initialization_seed
    rng = np.random.default_rng(np.random.SeedSequence([noise_seed, 12000, 32]))
    noise = rng.normal(0.0, args.noise_std, size=32)
    outside = np.abs(noise) > args.noise_limit
    while outside.any():
        noise[outside] = rng.normal(0.0, args.noise_std, size=int(outside.sum()))
        outside = np.abs(noise) > args.noise_limit
    unclipped = mean + noise
    initial = np.clip(unclipped, 0.0, 1.0).astype(np.float32)
    protocol = out / 'protocol'
    protocol.mkdir(parents=True, exist_ok=True)
    for name in ('evaluation_metadata.jsonl', 'support_candidates.jsonl', 'support_metadata.jsonl',
                 'support_comparison.csv', 'environment_physics_and_support.csv'):
        path = reference / 'protocol' / name
        if path.is_file():
            shutil.copyfile(path, protocol / name)
    base.write_json_atomic(protocol / 'active35.context_table.json',
        dict(records=active, num_groups=35, context_shape=[35, 1, 32], checkpoint_step=12000))
    synthetic = [dict(copy.deepcopy(record), context=initial.reshape(1, 32).tolist()) for record in active]
    base.write_json_atomic(protocol / 'initial_gaussian.context_table.json',
        dict(records=synthetic, num_groups=35, context_shape=[35, 1, 32], seed=args.seed,
             role='Synthetic shared initialization only; not a learned per-group Z table'))
    initialization = dict(identity, distribution='independent Gaussian, rejection-truncated per coordinate',
        random_generator='NumPy PCG64 / SeedSequence([seed, 12000, 32])',
        gaussian_noise_seed=noise_seed, inference_and_inner_loop_seed=args.seed,
        gaussian_std=args.noise_std, noise_bounds=[-args.noise_limit, args.noise_limit],
        context_bounds=[0.0, 1.0], active_group_count=35,
        active35_global_mean=mean.tolist(), sampled_noise=noise.tolist(),
        unclipped_initial_context=unclipped.tolist(), initial_context=initial.tolist(),
        clipped_dimensions=np.flatnonzero((unclipped < 0) | (unclipped > 1)).tolist(),
        sampled_noise_l2=float(np.linalg.norm(noise)),
        effective_initial_displacement_l2=float(np.linalg.norm(initial - mean)),
        shared_across_all_evaluation_environments=True)
    base.write_json_atomic(protocol / 'initialization.json', initialization)
    config = yaml.safe_load((reference / 'protocol/inference_config.yaml').read_text())
    if config['physical_context'].get('physical_context_oracle_friction', False):
        raise ValueError('Oracle conditioning is not allowed in learned-Z evaluation')
    config['dataset']['dataset_metadata_path'] = str(protocol / 'evaluation_metadata.jsonl')
    config['training']['seed'] = args.seed
    config['output'].update(ckpt_path=str(checkpoint), output_path=str(out / 'raw/initial_z'))
    (protocol / 'inference_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    source_lines = (reference / 'protocol/indices.env').read_text().splitlines()
    replacements = {'INITIAL_Z': ','.join(format(float(value), '.12g') for value in initial)}
    if selected_indices:
        envs = source['environments']
        replacements.update(
            ALL_INDICES=','.join(str(index) for env in envs for index in env['all_indices']),
            NORMAL_SUPPORTS=','.join(str(env['supports']['normal']) for env in envs),
            NORMAL_TRANSFER_MAP="'" + ';'.join(
                str(env['supports']['normal']) + ':' + ','.join(str(index) for index in env['all_indices']
                if index != env['supports']['normal']) for env in envs) + "'")
    (protocol / 'indices.env').write_text('\n'.join(
        line.split('=', 1)[0] + '=' + replacements[line.split('=', 1)[0]]
        if '=' in line and line.split('=', 1)[0] in replacements else line for line in source_lines) + '\n')
    roles = {key: source[key] for key in ('arms', 'environments', 'window')}
    role_digest = hashlib.sha256(json.dumps(roles, sort_keys=True).encode()).hexdigest()
    manifest = dict(source, seed=args.seed, reference_evaluation=str(reference),
        protocol_reused_exactly=False, fixed_case_roles_sha256=role_digest,
        initial_context='Mean of the paired active35 Z table plus truncated Gaussian noise; clamped to [0,1]',
        initial_context_table=str(protocol / 'initial_gaussian.context_table.json'),
        initialization_record=str(protocol / 'initialization.json'),
        multiseed_changed=(['inference/inner-loop random seed', 'shared initial Z']
                           if initialization_seed is None else ['shared initial Z']),
        initialization_seed=noise_seed,
        fixed_environment_support_query_selection=True)
    base.write_json_atomic(protocol / 'experiment.json', manifest)
    base.write_json_atomic(protocol / 'multiseed_provenance.json', dict(identity,
        reference_selection_seed=source['seed'], frozen_case_roles_sha256=role_digest,
        changed=manifest['multiseed_changed'],
        unchanged=['model and paired Z table', 'ID/OOD environments', 'support/query indices',
                   'window', 'adaptation LR/steps', 'scoring protocol'],
        source_results_untouched=True, source_checkpoint_tensors_untouched=True))
    base.write_json_atomic(marker, identity)
    print(json.dumps(dict(output=str(out), seed=args.seed, environments=len(source['environments']),
        queries=sum(len(e['common_query_indices']) for e in source['environments']),
        noise_std=args.noise_std, noise_limit=args.noise_limit,
        initial_displacement_l2=initialization['effective_initial_displacement_l2'],
        clipped_dimensions=initialization['clipped_dimensions'])), flush=True)


def summarize(parent, seeds=SEEDS, sources=None):
    completed, pending, rows = [], [], []
    for seed in seeds:
        out = sources[seed] if sources is not None else parent / f'seed{seed}'
        if not (out / '.evaluation_complete').is_file():
            pending.append(seed)
            continue
        completed.append(seed)
        with (out / 'assessment/full_metrics_by_subset.csv').open() as handle:
            rows.extend(dict(seed=seed, output_dir=str(out), **row) for row in csv.DictReader(handle))
    fields = ['psnr_main', 'ssim_main', 'lpips_multiview', 'centroid_ade_px', 'centroid_fde_px',
              'action_headline_task_success_rate', 'action_selected_is_oracle_rate']
    statistics = []
    for subset, method in sorted({(row['subset'], row['method']) for row in rows}):
        selected = [row for row in rows if (row['subset'], row['method']) == (subset, method)]
        metrics = {}
        for field in fields:
            values = np.asarray([float(row[field]) for row in selected if row.get(field) not in ('', None)])
            if len(values) and np.isfinite(values).all():
                metrics[field] = dict(mean=float(values.mean()),
                    std=float(values.std(ddof=1)) if len(values) > 1 else None, seeds=len(values))
        statistics.append(dict(subset=subset, method=method, metrics=metrics))
    parent.mkdir(parents=True, exist_ok=True)
    base.write_json_atomic(parent / 'summary.json', dict(seeds=list(seeds), completed=completed,
        pending=pending, all_complete=not pending, fixed_cases=True,
        scope='Joint robustness to inference randomness and perturbed shared Z initialization',
        noise_std=0.25, noise_bounds=[-0.5, 0.5], context_bounds=[0, 1], statistics=statistics))
    if rows:
        path = parent / 'metrics_by_seed.csv'
        temporary = path.with_suffix('.csv.partial')
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    print(json.dumps(dict(completed=completed, pending=pending, output=str(parent))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'index', 'finish', 'summarize'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, default=REFERENCE)
    parser.add_argument('--checkpoint', type=Path, default=PAIR / 'step-12000.safetensors')
    parser.add_argument('--table', type=Path, default=PAIR / 'step-12000.context_table.json')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--noise-std', type=float, default=0.25)
    parser.add_argument('--noise-limit', type=float, default=0.5)
    parser.add_argument('--initialization-seed', type=int)
    parser.add_argument('--mu-indices', help='Optional comma-separated environment mu_index subset')
    parser.add_argument('--seeds', default=','.join(map(str, SEEDS)))
    parser.add_argument('--combine-with', type=Path)
    args = parser.parse_args()
    seeds = tuple(int(value) for value in args.seeds.split(','))
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        parser.error('--seeds must contain distinct nonnegative integers')
    if args.phase == 'prepare':
        prepare(args)
    elif args.phase == 'summarize':
        parent = args.output_dir.resolve()
        summarize(parent, seeds)
        if args.combine_with is not None:
            previous = args.combine_with.resolve()
            previous_seeds = tuple(json.loads((previous / 'summary.json').read_text())['seeds'])
            if set(previous_seeds) & set(seeds):
                raise ValueError('Combined evaluations must have disjoint seeds')
            combined_seeds = previous_seeds + seeds
            sources = {seed: previous / f'seed{seed}' for seed in previous_seeds}
            sources.update({seed: parent / f'seed{seed}' for seed in seeds})
            summarize(parent / f'combined_{len(combined_seeds)}seeds', combined_seeds, sources)
    else:
        manifest = json.loads((args.output_dir / 'protocol/experiment.json').read_text())
        if args.seed is not None and manifest['seed'] != args.seed:
            raise ValueError('Requested seed differs from the prepared experiment')
        base.DATASET = Path(manifest['dataset_root'])
        base.plot_contexts = plot_contexts
        if args.phase == 'index':
            base.index_predictions(args.output_dir.resolve())
        else:
            base.finish(args.output_dir.resolve())


if __name__ == '__main__':
    main()
