#!/usr/bin/env python3
"""Restrict existing tilt metrics to the user's requested action per base mu."""
from pathlib import Path
import argparse
import csv
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TARGET_ACTIONS = {0.02:4, 0.06:2, 0.10:3, 0.15:4}
SEEDS = tuple(range(20261129,20261134))
FIELDS = ('centroid_ade_px','centroid_fde_px','psnr_main','ssim_main','lpips_multiview')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+'.partial')
    temporary.write_text(json.dumps(value,indent=2)+'\n')
    temporary.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path,default=ROOT/'outputs/infer_tilt_fixed_actions_main120_step12000_20env_k1')
    parser.add_argument('--multistart-dir',type=Path,default=ROOT/'outputs/infer_tilt_fixed_actions_step12000_env00_15_16_14_gaussian5_20261109')
    args=parser.parse_args()
    reference,parent=args.reference_dir.resolve(),args.multistart_dir.resolve()
    manifest=json.loads((reference/'protocol/experiment.json').read_text())
    sources={'original_mean':reference}
    sources.update({str(seed):parent/f'seed{seed}' for seed in SEEDS})
    outcomes={}
    for name,out in sources.items():
        path=out/'assessment/methods/normal/video_object_per_query.jsonl'
        if path.is_file() and (out/'.evaluation_complete').is_file():
            outcomes[name]={(int(row['mu_index']),int(row['action_id'])):row for row in read_rows(path)}
    result=[]
    summaries=[]
    order={mu:index for index,mu in enumerate(TARGET_ACTIONS)}
    environments=sorted(manifest['environments'],key=lambda env:(order[min(TARGET_ACTIONS,key=lambda mu:abs(mu-float(env['base_friction_mu'])))],-float(env['tilt_angle_deg'])))
    for env in environments:
        base=float(env['base_friction_mu'])
        base_key=min(TARGET_ACTIONS,key=lambda mu:abs(base-mu))
        if abs(base_key-base)>1e-6:
            raise ValueError(f'Unknown base friction: {base}')
        action=TARGET_ACTIONS[base_key]
        index=int(env['mu_index'])
        selected=[]
        for name,lookup in outcomes.items():
            row=lookup.get((index,action))
            if row is None:
                continue
            item=dict(mu_index=index,base_friction_mu=base,tilt_angle_deg=env['tilt_angle_deg'],
                equivalent_friction_mu=env['equivalent_friction_mu'],action_id=action,
                initialization=name,sample_index=row['sample_index'],prediction_path=row['prediction_path'],
                **{key:row.get(key) for key in FIELDS})
            result.append(item)
            if name!='original_mean': selected.append(item)
        original=next((row for row in result if row['mu_index']==index and row['initialization']=='original_mean'),None)
        best=min(selected,key=lambda row:row['centroid_ade_px']) if selected else None
        summary=dict(mu_index=index,base_friction_mu=base,tilt_angle_deg=env['tilt_angle_deg'],
            equivalent_friction_mu=env['equivalent_friction_mu'],action_id=action,
            original=original,gaussian_starts=selected,available_gaussian_start_count=len(selected),
            posthoc_best_by_requested_action_ADE=best,
            gaussian_ADE_mean=float(np.mean([row['centroid_ade_px'] for row in selected])) if selected else None,
            gaussian_ADE_std=float(np.std([row['centroid_ade_px'] for row in selected],ddof=1)) if len(selected)>1 else None)
        summaries.append(summary)
        print(json.dumps(dict(environment=index,base_mu=base,tilt=env['tilt_angle_deg'],action=action,
            original_ADE=original['centroid_ade_px'] if original else None,
            original_FDE=original['centroid_fde_px'] if original else None,
            starts=[dict(seed=row['initialization'],ADE=row['centroid_ade_px'],FDE=row['centroid_fde_px']) for row in selected],
            best_seed=best['initialization'] if best else None)),flush=True)
    output=parent/'requested_actions'
    output.mkdir(parents=True,exist_ok=True)
    path=output/'all_available_requested_action_metrics.csv'
    temporary=path.with_suffix('.csv.partial')
    with temporary.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(result[0]))
        writer.writeheader();writer.writerows(result)
    temporary.replace(path)
    atomic_json(output/'summary.json',dict(base_mu_to_zero_based_action=TARGET_ACTIONS,
        support_unchanged=True,ranking_uses_only_requested_action=True,
        success_rate_note='This is a specified-query prediction comparison, not a new ten-action selection success evaluation.',
        selection_note='Best-of-5 is selected after observing this query GT; all starts are retained.',
        environments=summaries))
    print('CSV='+str(path),flush=True)


if __name__=='__main__': main()
