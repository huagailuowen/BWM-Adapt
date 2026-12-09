#!/usr/bin/env python3
"""Report every tilted-environment start, and explicitly label post-hoc best-of-5."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SEEDS = tuple(range(20261129, 20261134))
ENVIRONMENTS = (0, 15, 16, 14)
METRICS = ('psnr_main', 'ssim_main', 'lpips_multiview', 'centroid_ade_px', 'centroid_fde_px',
           'action_headline_task_success_rate', 'action_selected_is_oracle_rate', 'action_mean_regret')


def load(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, required=True)
    args = parser.parse_args()
    parent, reference = args.output_dir.resolve(), args.reference_dir.resolve()
    source = load(reference / 'protocol/experiment.json')
    envs = {int(env['mu_index']): env for env in source['environments']}
    baseline = {int(row['mu_index']): row for row in
                read_csv(reference / 'assessment/full_metrics_per_environment.csv')}
    complete, pending, all_rows = [], [], []
    for seed in SEEDS:
        out = parent / f'seed{seed}'
        if not (out / '.evaluation_complete').is_file():
            pending.append(seed)
            continue
        complete.append(seed)
        trajectory = [json.loads(line) for line in
                      (out / 'arms/normal/context_trajectory.jsonl').read_text().splitlines() if line.strip()]
        measured = {int(row['mu_index']): row for row in
                    read_csv(out / 'assessment/full_metrics_per_environment.csv')}
        for index in ENVIRONMENTS:
            env = envs[index]
            support = env['supports']['normal']
            recent = [float(row['support_loss']) for row in trajectory
                      if int(row['sample_index']) == support and int(row['inner_step']) > 30
                      and row.get('support_loss') is not None]
            row = dict(initialization_seed=seed, inference_seed=source['seed'], mu_index=index,
                base_friction_mu=env['base_friction_mu'], tilt_angle_deg=env['tilt_angle_deg'],
                equivalent_friction_mu=env['equivalent_friction_mu'],
                support_index=support, query_count=len(env['common_query_indices']),
                support_fm_loss_last10_mean=float(np.mean(recent)) if recent else None,
                output_dir=str(out))
            for key in METRICS:
                value = measured[index]['normal_' + key]
                row[key] = float(value) if value not in ('', None) else None
                old = baseline[index]['normal_' + key]
                row['original_baseline_' + key] = float(old) if old not in ('', None) else None
            all_rows.append(row)
    summary = dict(completed_initializations=complete, pending_initializations=pending,
        all_complete=not pending, reference=str(reference), checkpoint_step=12000,
        inference_and_inner_loop_seed=source['seed'], only_initial_Z_changes=True,
        gaussian_std=0.25, gaussian_noise_bounds=[-0.5, 0.5], context_bounds=[0, 1],
        support_query_frozen=True, main_camera_only=True,
        best_definition='Post-hoc minimum mean query ADE; uses query GT and is not an online selection rule',
        original_baseline_note='Original completed full-20-environment run, reused for reference',
        support_selection_note='Smallest mean FM loss over last 10 support optimization steps; no query GT',
        environments=[])
    for index in ENVIRONMENTS:
        selected = [row for row in all_rows if row['mu_index'] == index]
        if not selected:
            continue
        eligible = [row for row in selected if row['centroid_ade_px'] is not None]
        best = min(eligible, key=lambda row: row['centroid_ade_px']) if eligible else None
        support_eligible = [row for row in selected if row['support_fm_loss_last10_mean'] is not None]
        support_best = min(support_eligible, key=lambda row: row['support_fm_loss_last10_mean']) if support_eligible else None
        statistics = {}
        for key in METRICS:
            values = np.asarray([row[key] for row in selected if row[key] is not None], dtype=float)
            if len(values) and np.isfinite(values).all():
                statistics[key] = dict(mean=float(values.mean()),
                    std=float(values.std(ddof=1)) if len(values) > 1 else None,
                    minimum=float(values.min()), maximum=float(values.max()))
        summary['environments'].append(dict(mu_index=index,
            base_friction_mu=envs[index]['base_friction_mu'], tilt_angle_deg=envs[index]['tilt_angle_deg'],
            equivalent_friction_mu=envs[index]['equivalent_friction_mu'], statistics=statistics,
            posthoc_best_by_query_ADE=best, selected_by_support_loss=support_best,
            every_initialization=selected))
    parent.mkdir(parents=True, exist_ok=True)
    atomic_json(parent / 'multistart_summary.json', summary)
    if all_rows:
        path = parent / 'all_initializations_per_environment.csv'
        temporary = path.with_suffix('.csv.partial')
        with temporary.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        temporary.replace(path)
    print(json.dumps(dict(completed=complete, pending=pending, output=str(parent))), flush=True)


if __name__ == '__main__':
    main()
