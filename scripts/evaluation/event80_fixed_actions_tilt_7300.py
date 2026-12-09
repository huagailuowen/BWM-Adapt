#!/usr/bin/env python3
"""Evaluate protected fixed-actions step7300 on all 20 new tilt environments."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.evaluation import event80_support_experiments as base
from scripts.evaluation.event80_fixed_actions_7300 import TRAIN, DATASET as FLAT_DATASET, plot_contexts


def prepare(args):
    out=args.output_dir.resolve()
    dataset=args.dataset_root.resolve()
    checkpoint=args.checkpoint.resolve()
    table_path=args.table.resolve()
    from wan_video_action.evaluation.resume import guard_evaluation_root
    guard_evaluation_root(out)
    manifest_path=out/'protocol/experiment.json'
    if manifest_path.exists():
        previous=json.loads(manifest_path.read_text())
        if (previous['checkpoint'],previous['dataset_root'],previous['seed']) != (str(checkpoint),str(dataset),args.seed):
            raise ValueError('Existing evaluation has a different dataset/checkpoint/seed')
        print(f'[reuse_protocol] {out}',flush=True)
        return
    if 'protected_checkpoints/step-7300' not in str(checkpoint) or not checkpoint.is_file() or not table_path.is_file():
        raise ValueError('The protected step7300 model/Z pair is required')
    episodes=sorted(json.loads((dataset/'episodes.json').read_text()),key=lambda row:int(row['episode_index']))
    if len(episodes)!=200 or [int(e['episode_index']) for e in episodes]!=list(range(200)):
        raise ValueError('Expected 200 contiguous episodes, not the old 150-episode tilt set')
    for action in range(10):
        name=f'action{action:02d}_commands_120frames.npy'
        if not np.array_equal(np.load(dataset/name),np.load(FLAT_DATASET/name)):
            raise ValueError(f'Tilt and training action templates differ: {name}')
    plan=json.loads((TRAIN/'run_plan.json').read_text())
    order=plan['cache']['group_order']
    training_mus=[float(plan['friction_values'][index]) for index in order]
    table=json.loads(table_path.read_text())
    active_records=[record for record in table['records']
                    if any(abs(float(record['friction_mu'])-mu)<1e-6 for mu in training_mus)]
    if len(active_records)!=35:
        raise ValueError('Only the same 35 active training Z values may define initialization/PCA')
    initial=np.stack([np.asarray(record['context']) for record in active_records]).mean(0).reshape(-1)
    rows=[]
    groups={}
    for index,episode in enumerate(episodes):
        group=int(episode['environment_id'])
        eq=float(episode['equivalent_friction_mu'])
        theta=float(episode['tilt_angle_deg'])
        original=float(episode['base_friction_mu'])
        row=dict(sample_id=f'tilt_fixed:ep{index:06d}:frames0065-0105',episode_index=index,
            video=[f'main_camera_lerobot/videos/chunk-000/observation.images.image/episode_{index:06d}.mkv'],
            action=f'main_camera_lerobot/data/chunk-000/episode_{index:06d}.parquet',
            start_frame=65,end_frame=105,length=41,total_frames=int(episode['steps']),
            valid_frames=41,pad_short=False,chunk_type='push_65_105',
            prompt='observe how the box slides after a short robot push',
            mu_index=group,context_group_id=group,friction_mu=eq,
            equivalent_friction_mu=eq,base_friction_mu=original,tilt_angle_deg=theta,
            action_id=int(episode['action_id']),push_amplitude=float(episode['A']),
            push_action_peak_x=float(episode['A']),push_steps=int(episode['fixed_stop_offset']),
            gravity_activation_frame=episode.get('gravity_activation_frame'),
            physics_protocol=episode.get('physics_protocol'),
            evaluation_regime='flat_control' if abs(theta)<1e-6 else 'tilt_transfer')
        if row['total_frames']!=120:
            raise ValueError(f'Expected 120 frames, episode {index}')
        for relative in row['video']+[row['action']]:
            if not (dataset/relative).is_file():
                raise FileNotFoundError(dataset/relative)
        rows.append(row)
        groups.setdefault(group,[]).append(index)
    if set(groups)!=set(range(20)) or any(len(indices)!=10 for indices in groups.values()):
        raise ValueError('Expected twenty separate physical environments with ten actions each')
    tasks=[(row,str(dataset),5,3) for row in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        measured=list(executor.map(base._measure_candidate,tasks))
    environments=[]
    for group,indices in sorted(groups.items()):
        if len({rows[index]['action_id'] for index in indices})!=10:
            raise ValueError(f'Environment {group} has duplicate/missing actions')
        chosen,reason=base._choose_candidate([measured[index] for index in indices],25.,60.)
        support=int(chosen['sample_index'])
        row=rows[support]
        query=[index for index in sorted(indices,key=lambda i:rows[i]['action_id']) if index!=support]
        eq=row['equivalent_friction_mu']
        match=any(abs(eq-mu)<1e-6 for mu in training_mus)
        # Matching an equivalent mu does NOT make an unseen tilted physics setup ID.
        domain='id' if row['evaluation_regime']=='flat_control' and match else 'ood'
        environments.append(dict(environment_id=f'tilt_env{group:02d}',mu_index=group,
            friction_mu=eq,equivalent_friction_mu=eq,base_friction_mu=row['base_friction_mu'],
            tilt_angle_deg=row['tilt_angle_deg'],equivalent_mu_matches_active_training=match,
            domain=domain,regime=row['evaluation_regime'],all_indices=indices,
            supports={'normal':support},common_query_indices=query,
            support_info={'normal':dict(sample_index=support,action_id=row['action_id'],
                A=row['push_amplitude'],push_steps=row['push_steps'],
                displacement_px=chosen['final_displacement_px'],valid_endpoint=chosen['valid_endpoint'],
                visible_fraction=chosen['visible_fraction'],reason=reason)}))
    protocol=out/'protocol'
    protocol.mkdir(parents=True,exist_ok=True)
    base.write_jsonl_atomic(protocol/'evaluation_metadata.jsonl',rows)
    base.write_jsonl_atomic(protocol/'support_candidates.jsonl',measured)
    base.write_json_atomic(protocol/'active35.context_table.json',dict(records=active_records,num_groups=35,context_shape=[35,1,32]))
    config=yaml.safe_load((TRAIN/'config.yaml').read_text())
    config['dataset'].update(dataset_base_path=str(dataset),dataset_metadata_path=str(protocol/'evaluation_metadata.jsonl'))
    config['physical_context']['physical_context_oracle_friction']=False
    config['training']['seed']=args.seed
    config['output'].update(ckpt_path=str(checkpoint),output_path=str(out/'raw/initial_z'))
    (protocol/'inference_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    supports=[environment['supports']['normal'] for environment in environments]
    transfer=';'.join(str(e['supports']['normal'])+':'+','.join(map(str,e['common_query_indices'])) for e in environments)
    (protocol/'indices.env').write_text('\n'.join([
        "ARMS='normal'",'ALL_INDICES='+','.join(map(str,range(200))),
        'ACTIVE_FRICTIONS='+','.join(map(str,training_mus)),
        'INITIAL_Z='+','.join(format(value,'.12g') for value in initial),
        'NORMAL_SUPPORTS='+','.join(map(str,supports)),f"NORMAL_TRANSFER_MAP='{transfer}'",'']))
    manifest=dict(mode='tilt20_transfer',seed=args.seed,checkpoint=str(checkpoint),dataset_root=str(dataset),
        arms=['normal'],environments=environments,window=[65,105],camera_views=['observation.images.image'],
        initial_context='Mean of exactly 35 active training Z entries',
        inner_steps=40,inner_lr_schedule='3.0:10,1.5:10,0.5:10,0.15:10',context_dtype='fp32',
        context_clamp=[0,1],context_reg_weight=.001,
        primary_query_policy='One informative support, nine disjoint read-only actions per physical environment',
        action_selection_policy='Observed support endpoint plus nine predicted query endpoints, original target rules',
        physical_labels='Base mu, tilt, equivalent mu and activation metadata are diagnostics ONLY, never model/support-loss inputs',
        equivalent_friction_formula='mu_eq = base_mu*cos(theta) - sin(theta), for +x sliding',
        physics_protocol='matched_contact_then_tilt; object-only gravity switches after primary contact release + 6ms',
        action_templates_identical_to_training=True,query_ground_truth_used_for_adaptation=False,
        source_checkpoint_untouched=True,wrist_metrics=None)
    base.write_json_atomic(protocol/'experiment.json',manifest)
    base.write_csv(protocol/'environment_physics_and_support.csv',[
        {key:e[key] for key in ('mu_index','base_friction_mu','tilt_angle_deg','equivalent_friction_mu','domain','regime','equivalent_mu_matches_active_training')}
        |e['support_info']['normal'] for e in environments])
    print(json.dumps(dict(output=str(out),environment_count=20,support_count=20,query_count=180,
        environments=[{key:e[key] for key in ('mu_index','equivalent_friction_mu','base_friction_mu','tilt_angle_deg','supports','support_info')} for e in environments]),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','index','finish'))
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--dataset-root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--table',type=Path,required=True)
    parser.add_argument('--mode',choices=('tilt',),default='tilt')
    parser.add_argument('--seed',type=int,default=20260708)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    base.DATASET=args.dataset_root.resolve()
    base.plot_contexts=plot_contexts
    if args.phase=='prepare':
        prepare(args)
    elif args.phase=='index':
        base.index_predictions(args.output_dir.resolve())
    else:
        base.finish(args.output_dir.resolve())


if __name__=='__main__':
    main()
