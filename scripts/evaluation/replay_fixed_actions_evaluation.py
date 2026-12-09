#!/usr/bin/env python3
"""Replay a completed fixed-actions protocol with another paired checkpoint.

Environment/support/query selection, metadata, targets, seeds and adaptation
settings stay frozen. Only weights and their matching active-Z initialization
change. No source results or checkpoint tensors are modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluation import event80_support_experiments as base
from scripts.evaluation.event80_fixed_actions_7300 import plot_contexts
from wan_video_action.evaluation.resume import guard_evaluation_root


def prepare(args):
    out=args.output_dir.resolve()
    reference=args.reference_dir.resolve()
    checkpoint=args.checkpoint.resolve()
    table_path=args.table.resolve()
    source_manifest=reference/'protocol/experiment.json'
    source=json.loads(source_manifest.read_text())
    if not (reference/'.evaluation_complete').is_file():
        raise ValueError('Reference evaluation must be complete before its protocol is frozen')
    if out==reference:
        raise ValueError('Replay output must be a new directory, never the reference evaluation')
    if int(source['seed'])!=args.seed or source['window']!=[65,105]:
        raise ValueError('Replay must preserve reference seed and window exactly')
    match=re.fullmatch(r'step-(\d+)\.safetensors',checkpoint.name)
    if not match or 'protected_checkpoints' not in str(checkpoint.parent):
        raise ValueError('Replay requires a permanently protected checkpoint')
    step=int(match.group(1))
    if not checkpoint.is_file() or not table_path.is_file() or not (checkpoint.parent/'.complete').is_file():
        raise FileNotFoundError('The complete protected model/Z pair is required')
    if table_path.name!=f'step-{step}.context_table.json':
        raise ValueError('Model and Z table checkpoint steps differ')
    guard_evaluation_root(out)
    target_manifest=out/'protocol/experiment.json'
    if target_manifest.exists():
        previous=json.loads(target_manifest.read_text())
        if (previous['checkpoint'],previous['reference_evaluation'],previous['seed'])!=(str(checkpoint),str(reference),args.seed):
            raise ValueError('Existing replay uses a different checkpoint/reference/seed')
        print(f'[reuse_protocol] {out}',flush=True)
        return
    reference_table=json.loads((reference/'protocol/active35.context_table.json').read_text())['records']
    records=json.loads(table_path.read_text())['records']
    mus=np.array([float(record['friction_mu']) for record in records])
    active=[]
    used=set()
    for ref in reference_table:
        index=int(np.argmin(np.abs(mus-float(ref['friction_mu']))))
        if abs(mus[index]-float(ref['friction_mu']))>1e-6 or index in used:
            raise ValueError('Matching checkpoint does not contain the same active-35 environments')
        used.add(index)
        active.append(records[index])
    z=np.stack([np.asarray(record['context']).reshape(-1) for record in active])
    if z.shape!=(35,32) or not np.isfinite(z).all():
        raise ValueError(f'Invalid replay active-Z table: {z.shape}')
    initial=z.mean(0)
    protocol=out/'protocol'
    protocol.mkdir(parents=True,exist_ok=True)
    for name in ('evaluation_metadata.jsonl','support_candidates.jsonl','support_metadata.jsonl',
                 'support_comparison.csv','environment_physics_and_support.csv'):
        path=reference/'protocol'/name
        if path.is_file():
            shutil.copyfile(path,protocol/name)
    base.write_json_atomic(protocol/'active35.context_table.json',
        dict(records=active,num_groups=35,context_shape=[35,1,32],checkpoint_step=step))
    config=yaml.safe_load((reference/'protocol/inference_config.yaml').read_text())
    if config['physical_context'].get('physical_context_oracle_friction',False):
        raise ValueError('This is learned-Z replay, not an oracle-friction evaluation')
    config['dataset']['dataset_metadata_path']=str(protocol/'evaluation_metadata.jsonl')
    config['output'].update(ckpt_path=str(checkpoint),output_path=str(out/'raw/initial_z'))
    config['training']['seed']=args.seed
    (protocol/'inference_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    environments=source['environments']
    roles=dict(arms=source['arms'],environments=environments,window=source['window'],seed=source['seed'])
    role_digest=hashlib.sha256(json.dumps(roles,sort_keys=True).encode()).hexdigest()
    source_env={}
    for line in (reference/'protocol/indices.env').read_text().splitlines():
        if '=' in line:
            key,value=line.split('=',1)
            source_env[key]=value
    lines=[f"ARMS='{' '.join(source['arms'])}'",
           'ALL_INDICES='+','.join(str(index) for e in environments for index in e['all_indices']),
           'ACTIVE_FRICTIONS='+source_env['ACTIVE_FRICTIONS'],
           'INITIAL_Z='+','.join(format(value,'.12g') for value in initial)]
    for arm in source['arms']:
        supports=[e['supports'][arm] for e in environments]
        transfer=';'.join(str(e['supports'][arm])+':'+','.join(str(index) for index in e['all_indices'] if index!=e['supports'][arm]) for e in environments)
        lines += [arm.upper()+'_SUPPORTS='+','.join(map(str,supports)),
                  f"{arm.upper()}_TRANSFER_MAP='{transfer}'"]
    (protocol/'indices.env').write_text('\n'.join(lines)+'\n')
    manifest=dict(source,checkpoint=str(checkpoint),checkpoint_step=step,
        reference_evaluation=str(reference),reference_protocol_sha256=role_digest,
        protocol_reused_exactly=True,matching_z_table=str(table_path),
        initial_context=f'Mean of exactly 35 active Z entries from paired checkpoint step {step}')
    base.write_json_atomic(target_manifest,manifest)
    base.write_json_atomic(protocol/'replay_provenance.json',dict(checkpoint_step=step,
        checkpoint=str(checkpoint),paired_z_table=str(table_path),reference_evaluation=str(reference),
        reference_manifest_sha256=hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
        frozen_roles_sha256=role_digest,unchanged=['environment IDs','support/query indices','seed','metadata','action statistics','adaptation settings','scoring protocol'],
        changed=['model weights','paired active-Z values and their mean initialization'],
        source_results_untouched=True,source_checkpoint_tensors_untouched=True))
    print(json.dumps(dict(output=str(out),checkpoint_step=step,reference=str(reference),
        environments=len(environments),arms=source['arms'],query_count=sum(len(e['common_query_indices']) for e in environments),
        frozen_roles_sha256=role_digest),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','index','finish'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--reference-dir',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--table',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=20260708)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.phase=='prepare':
        prepare(args)
    else:
        manifest=json.loads((args.output_dir/'protocol/experiment.json').read_text())
        base.DATASET=Path(manifest['dataset_root'])
        base.plot_contexts=plot_contexts
        if args.phase=='index':
            base.index_predictions(args.output_dir.resolve())
        else:
            base.finish(args.output_dir.resolve())


if __name__=='__main__':
    main()
