#!/usr/bin/env python3
"""Causal rolling-support adaptation across a controlled friction switch."""
from __future__ import annotations

import argparse
import copy
import csv
import fcntl
from functools import lru_cache
import hashlib
import html
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
REFERENCE = ROOT / 'outputs/infer_fixed_actions_main120_step12000_standard_id5_ood5'
PAIRS = ((20, 79), (59, 0), (19, 78), (60, 1))
SEED = 20261109


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save(path, value):
    atomic_text(path, json.dumps(value, indent=2) + '\n')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare(out):
    source = load(REFERENCE / 'protocol/experiment.json')
    if not (REFERENCE / '.evaluation_complete').is_file() or source['checkpoint_step'] != 12000:
        raise ValueError('A completed step12000 reference is required')
    checkpoint = Path(source['checkpoint'])
    if not checkpoint.is_file() or not (checkpoint.parent / '.complete').is_file():
        raise FileNotFoundError('Permanent paired checkpoint is unavailable')
    metadata = rows(REFERENCE / 'protocol/evaluation_metadata.jsonl')
    environments = {int(e['mu_index']): e for e in source['environments']}
    candidates = {int(r['sample_index']): r for r in rows(REFERENCE / 'protocol/support_candidates.jsonl')}
    rng = np.random.default_rng(SEED)
    pairs, scoring_envs, scoring_rows = [], [], []
    for pair_index, indices in enumerate(PAIRS):
        before, after = [environments[index] for index in indices]
        if before['domain'] != after['domain']:
            raise ValueError('Both sides of a pair must have the same ID/OOD classification')
        pair_id = f'pair{pair_index:02d}_{before["domain"]}'
        observations, pool_records = [], []
        for env in (before, after):
            center = int(env['support_info']['normal']['action_id'])
            first = min(5, max(0, center - 2))
            pool = list(range(first, first + 5))
            order = [center] + list(map(int, rng.permutation([a for a in pool if a != center])))
            pool_records.append(dict(mu_index=env['mu_index'], friction_mu=env['friction_mu'],
                informative_center_action=center, action_pool=pool, presentation_order=order,
                candidates=[candidates[int(env['mu_index']) * 10 + action] for action in pool]))
            for action in order:
                time = len(observations) + 1
                support = int(env['mu_index']) * 10 + action
                history = [r['support_sample_index'] for r in observations] + [support]
                memory = history[-3:]
                weights = np.power(2.0, np.arange(len(memory)))
                weights /= weights.sum()
                base_index = len(scoring_rows)
                environment_id = f'{pair_id}_t{time:02d}'
                query_indices = list(range(base_index, base_index + 10))
                observation = dict(time=time, environment_id=environment_id,
                    mu_index=int(env['mu_index']), friction_mu=float(env['friction_mu']),
                    support_sample_index=support, support_action_id=action,
                    memory_sample_indices=memory, memory_weights=weights.tolist(),
                    memory_observation_times=list(range(max(1, time - 2), time + 1)),
                    evaluation_indices=query_indices,
                    adaptation_seed=SEED + pair_index * 1000 + time * 37)
                observations.append(observation)
                scoring_envs.append(dict(environment_id=environment_id, domain=env['domain'],
                    friction_mu=env['friction_mu'], mu_index=env['mu_index'],
                    support_indices=[], query_indices=query_indices,
                    adaptation_support_sample_indices=memory, adaptation_weights=weights.tolist(),
                    pair_id=pair_id, observation_time=time))
                for query_action, virtual_index in enumerate(query_indices):
                    actual = int(env['mu_index']) * 10 + query_action
                    row = copy.deepcopy(metadata[actual])
                    row.update(sample_id=f'online_switch:{pair_id}:t{time:02d}:a{query_action:02d}',
                        sample_index=virtual_index, source_sample_index=actual,
                        environment_id=environment_id, pair_id=pair_id, observation_time=time)
                    scoring_rows.append(row)
        pairs.append(dict(pair_id=pair_id, domain=before['domain'],
            direction='low_to_high' if before['friction_mu'] < after['friction_mu'] else 'high_to_low',
            before_mu=before['friction_mu'], after_mu=after['friction_mu'],
            switch_before_observation=6, support_pools=pool_records, observations=observations))
    plan = dict(checkpoint=str(checkpoint), paired_table=source['matching_z_table'],
        reference=str(REFERENCE), dataset_root=source['dataset_root'], seed=SEED, window=[65, 105],
        pairs=pairs, initial_context='Mean of the paired active35 Z table, shared by all four pairs',
        carry_previous_Z=True, clear_memory_at_switch=False, model_receives_switch_indicator=False,
        model_receives_friction=False, memory_size=3, recency_weights_old_to_new=[1, 2, 4],
        normalize_memory_weights=True, inner_steps=40, inner_lr_schedule='3.0:10,1.5:10,0.5:10,0.15:10',
        context_dtype='fp32', context_reg_weight=0.001, context_reg_anchor='previous online Z',
        context_bounds=[0, 1], grad_clip=1.0, denoising_steps=25,
        evaluation_actions=10, all_action_outcomes_model_predicted=True,
        support_endpoint_used_for_action_selection=False,
        scope='Friction changes between reset-object push clips, not within a push clip',
        support_selection='Controlled oracle-informative center plus four adjacent action levels',
        temporal_seed_policy='Same generation seed per pair/action at every observation time')
    plan_path = out / 'protocol/plan.json'
    if plan_path.is_file() and load(plan_path) != plan:
        raise ValueError('Refusing to alter the protocol of an existing online experiment')
    out.mkdir(parents=True, exist_ok=True)
    save(plan_path, plan)
    save(out / 'protocol/active35.context_table.json', load(REFERENCE / 'protocol/active35.context_table.json'))
    atomic_text(out / 'protocol/evaluation_metadata.jsonl',
        ''.join(json.dumps(row) + '\n' for row in scoring_rows))
    save(out / 'protocol/primary_manifest.json', dict(evaluation_id='event80_online_switch_w3_124',
        protocol='Rolling three-clip support; all ten candidate outcomes are predictions',
        support_size=3, scoring_support_indices_empty_to_forbid_GT_candidates=True,
        environments=scoring_envs))
    runtime = yaml.safe_load((REFERENCE / 'protocol/inference_config.yaml').read_text())
    runtime['training']['seed'] = SEED
    runtime['dataset']['dataset_metadata_path'] = str(REFERENCE / 'protocol/evaluation_metadata.jsonl')
    runtime['output'].update(ckpt_path=str(checkpoint), output_path=str(out / 'raw/online'))
    atomic_text(out / 'protocol/inference_config.yaml', yaml.safe_dump(runtime, sort_keys=False))
    evaluation = yaml.safe_load((REFERENCE / 'protocol/evaluation_config.yaml').read_text())
    evaluation.update(benchmark_root=str(out), protocol_path=str(out / 'protocol/primary_manifest.json'),
        metadata_path=str(out / 'protocol/evaluation_metadata.jsonl'), output_root=str(out / 'assessment'),
        methods={'online': 'methods/online'}, use_model_predictions_for_support=True,
        metadata_index_mode='row_order')
    atomic_text(out / 'protocol/evaluation_config.yaml', yaml.safe_dump(evaluation, sort_keys=False))
    print(json.dumps(dict(output=str(out), pairs=4, online_updates=40, predicted_videos=400,
                         all_ten_actions_predicted=True, plan_sha256=digest(plan))), flush=True)


def infer(out, model_path, checkpoint):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('GPU inference requires a compute allocation')
    import torch
    import infer_stage2_ttt as core
    from infer import build_infer_dataset, build_pipeline, prepare_sample_for_rollout
    from scripts.evaluation import infer_fixed_actions_entry as single_view
    from wan_video_action.evaluation.resume import video_complete, quarantine
    from wan_video_action.utils import set_global_seed

    plan = load(out / 'protocol/plan.json')
    native_parse = core.parse_args

    def online_main():
        args = native_parse()
        args.ttt_support_loss_reduction = 'mean'
        lock = (out / '.run.lock').open('a')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        set_global_seed(SEED)
        dataset = build_infer_dataset(args)
        pipe = build_pipeline(args)
        core._freeze_pipe(pipe)
        records = load(out / 'protocol/active35.context_table.json')['records']
        mean = np.stack([np.asarray(r['context'], dtype=np.float64) for r in records]).mean(0)
        initial = torch.tensor(mean, dtype=torch.float32, device=pipe.device)

        @lru_cache(maxsize=128)
        def sample(index):
            return dataset[index]

        for pair_index, pair in enumerate(plan['pairs']):
            context = initial.clone()
            for observation in pair['observations']:
                time = observation['time']
                state_path = out / 'adaptation' / pair['pair_id'] / f'step{time:02d}.json'
                identity = dict(plan_sha256=digest(plan), pair_id=pair['pair_id'], time=time,
                    initial_context=context.detach().float().cpu().tolist(),
                    memory_sample_indices=observation['memory_sample_indices'],
                    memory_weights=observation['memory_weights'], seed=observation['adaptation_seed'])
                if state_path.is_file():
                    state = load(state_path)
                    if state['identity'] != identity:
                        raise ValueError(f'Saved online state has a different predecessor: {state_path}')
                    context = torch.tensor(state['context'], dtype=torch.float32, device=pipe.device)
                    if context.shape != initial.shape or not torch.isfinite(context).all():
                        raise ValueError(f'Invalid saved context: {state_path}')
                else:
                    memory = [sample(index) for index in observation['memory_sample_indices']]
                    weights = observation['memory_weights']
                    calls = []
                    original_loss = core._flow_match_loss

                    def weighted_loss(*positional, **keyword):
                        position = len(calls) % len(memory)
                        loss = original_loss(*positional, **keyword)
                        calls.append(dict(inner_step=(len(calls) // len(memory)) + 1,
                            memory_position=position, sample_index=observation['memory_sample_indices'][position],
                            normalized_weight=weights[position], raw_fm_loss=float(loss.detach().float().cpu())))
                        # The native accumulated gradient divides by memory size.
                        # This factor makes the result exactly sum_j w_j grad(L_j).
                        return loss * (len(memory) * weights[position])

                    set_global_seed(observation['adaptation_seed'])
                    core._flow_match_loss = weighted_loss
                    try:
                        adapted, losses, _, metrics, trajectory = core._adapt_ttt_state(
                            pipe, memory, args, adapter_named_params=[], base_adapter_state={},
                            initial_context=context, target_context=None,
                            trajectory_meta=dict(pair_id=pair['pair_id'], observation_time=time,
                                sample_index=observation['support_sample_index']))
                    finally:
                        core._flow_match_loss = original_loss
                    if len(calls) != 40 * len(memory) or len(trajectory) != 41:
                        raise RuntimeError('Unexpected native weighted-loss call count or inner-step count')
                    if not torch.isfinite(adapted).all():
                        raise FloatingPointError('Nonfinite online context')
                    state = dict(identity=identity, context=adapted.detach().float().cpu().tolist(),
                        losses=losses, metrics=metrics, trajectory=trajectory, support_fm_losses=calls,
                        observation=observation, model_and_table_step=12000,
                        context_step_delta_l2=float((adapted - context).float().norm().cpu()))
                    save(state_path, state)
                    context = adapted
                for action, virtual in enumerate(observation['evaluation_indices']):
                    actual = observation['mu_index'] * 10 + action
                    path = out / 'raw/online' / f'sample{virtual:04d}_episode{actual:06d}_frames0065-0105.mp4'
                    if not video_complete(path):
                        if path.exists():
                            quarantine(path, out, 'incomplete_online_prediction')
                        path.parent.mkdir(parents=True, exist_ok=True)
                        rollout = prepare_sample_for_rollout(copy.copy(sample(actual)), actual, pipe, args)
                        rollout.update(physical_context=context, output_path=str(path))
                        args.seed = SEED + pair_index * 10000 + action
                        set_global_seed(args.seed)
                        with torch.no_grad():
                            core._run_autoregressive(pipe=pipe, sample=rollout, args=args)
                    link = out / 'methods/online/predictions' / path.name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    if not link.exists() and not link.is_symlink():
                        link.symlink_to(os.path.relpath(path, link.parent))
                save(out / 'progress.json', dict(pair_id=pair['pair_id'], observation=time,
                    completed_online_updates=pair_index * 10 + time, total_online_updates=40,
                    current_mu=observation['friction_mu'], observed_support=observation['support_sample_index'],
                    memory_indices=observation['memory_sample_indices'], weights=observation['memory_weights']))
                print(f'[online_done] {pair["pair_id"]} observation={time} mu={observation["friction_mu"]} '
                      f'memory={observation["memory_sample_indices"]} weights={observation["memory_weights"]}', flush=True)
        save(out / '.raw_complete', dict(online_updates=40, predictions=400, plan_sha256=digest(plan)))

    core.main = online_main
    sys.argv = ['event80_online_friction_switch.py', 'stage2',
        '--config', str(out / 'protocol/inference_config.yaml'), '--model_paths', str(model_path),
        '--ckpt_path', str(checkpoint), '--stage2_ckpt_path', str(checkpoint),
        '--output_path', str(out / 'raw/online'), '--ttt_adapt_scope', 'context',
        '--ttt_context_fp32', '--ttt_support_gradient_accumulation',
        '--stage2_inner_steps', '40', '--stage2_inner_lr', '3.0',
        '--stage2_inner_lr_schedule', plan['inner_lr_schedule'],
        '--stage2_inner_grad_clip', '1', '--stage2_context_reg_weight', '0.001',
        '--stage2_context_clamp_min', '0', '--stage2_context_clamp_max', '1',
        '--num_inference_steps', '25', '--cfg_scale', '1', '--fps', '20', '--quality', '6', '--seed', str(SEED)]
    single_view.main()


def mean_finite(values):
    values = [float(v) for v in values if v is not None and np.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def metric_summary(video, decisions):
    eligible = [r for r in decisions if r['status'] == 'ok' and r['candidate_set_complete'] and r['oracle_reachable']]
    result = {key: mean_finite([row.get(key) for row in video]) for key in
              ('psnr_main', 'ssim_main', 'lpips_multiview', 'centroid_ade_px', 'centroid_fde_px')}
    result.update(query_count=len(video), eligible_action_decisions=len(eligible),
        task_success_rate=mean_finite([r['task_success'] for r in eligible]),
        strict_action_success_rate=mean_finite([r['selected_is_oracle'] for r in eligible]))
    return result


def write_csv(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.csv.partial')
    with temporary.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    temporary.replace(path)


def color(mu):
    fraction = np.clip((float(mu) - 0.002) / 0.198, 0, 1)
    rgb = np.rint(np.array([35, 90, 200]) * (1 - fraction) + np.array([215, 45, 45]) * fraction).astype(int)
    return '#%02x%02x%02x' % tuple(rgb)


def pca_plot(path, table, states, pairs):
    z = np.stack([np.asarray(r['context']).reshape(-1) for r in table['records']])
    center = z.mean(0)
    _, singular, basis = np.linalg.svd(z - center, full_matrices=False)
    var = singular[:2] ** 2 / np.square(singular).sum()
    projected = (z - center) @ basis[:2].T
    points = {(pair['pair_id'], o['time']):
              (np.asarray(states[(pair['pair_id'], o['time'])]['context']).reshape(-1) - center) @ basis[:2].T
              for pair in pairs for o in pair['observations']}
    all_points = np.vstack([projected, *[point.reshape(1, 2) for point in points.values()]])
    low, high = all_points.min(0), all_points.max(0)
    span = np.maximum(high - low, 1e-5)

    def xy(point):
        position = (point - low) / span
        return 75 + 650 * position[0], 510 - 420 * position[1]

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="800" height="610" viewBox="0 0 800 610">',
           '<rect width="800" height="610" fill="white"/>',
           '<g font-family="sans-serif" font-size="12" fill="#222">',
           '<text x="45" y="27">Rolling-support friction switch: training and inference Z</text>',
           '<text x="45" y="49">Blue = low friction; red = high friction. Numbers = observation 1-10.</text>',
           f'<text x="310" y="550">PC1 ({var[0]:.1%})</text>',
           f'<text x="12" y="300" transform="rotate(-90 12 300)">PC2 ({var[1]:.1%})</text>']
    for record, point in zip(table['records'], projected):
        x, y = xy(point)
        svg.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="4" fill="{color(record["friction_mu"])}" stroke="white"><title>training time mu={record["friction_mu"]}</title></circle>')
    for pair in pairs:
        coordinates = [xy(points[(pair['pair_id'], o['time'])]) for o in pair['observations']]
        svg.append('<polyline points="' + ' '.join(f'{x:.3f},{y:.3f}' for x, y in coordinates) + '" fill="none" stroke="#777" stroke-opacity="0.4"/>')
        for observation, (x, y) in zip(pair['observations'], coordinates):
            border = '#111' if pair['domain'] == 'ood' else 'white'
            svg.append(f'<path d="M{x:.3f},{y-6:.3f} L{x-5.2:.3f},{y+4:.3f} L{x+5.2:.3f},{y+4:.3f} Z" fill="{color(observation["friction_mu"])}" stroke="{border}" stroke-width="1.3"><title>{html.escape(pair["pair_id"])} inference time {observation["time"]}</title></path>')
            svg.append(f'<text x="{x+6:.3f}" y="{y-5:.3f}" font-size="10">{observation["time"]}</text>')
    svg += ['<circle cx="55" cy="580" r="4" fill="#777"/><text x="68" y="584">training time Z</text>',
            '<path d="M250,574 L245,584 L255,584 Z" fill="#777" stroke="#111"/><text x="263" y="584">inference time Z (black border = OOD)</text>', '</g></svg>']
    atomic_text(path, '\n'.join(svg))


def finish(out):
    from PIL import Image, ImageDraw
    import cv2
    import imageio.v2 as imageio
    from wan_video_action.evaluation.io import read_video_frames
    from wan_video_action.evaluation.resume import quarantine
    plan = load(out / 'protocol/plan.json')
    metadata = rows(out / 'protocol/evaluation_metadata.jsonl')
    measured = rows(out / 'assessment/methods/online/video_object_per_query.jsonl')
    decisions = rows(out / 'assessment/methods/online/action_decisions.jsonl')
    if len(measured) != 400 or {r['sample_index'] for r in measured} != set(range(400)):
        raise RuntimeError('All 400 query predictions must have metrics')
    if any(r.get('selected_outcome_source') == 'observed_support' for r in decisions):
        raise RuntimeError('Observed GT support leaked into action selection')
    states, summaries, frames_for = {}, [], {}

    def comparison_complete(path, width, height):
        if not path.is_file():
            return False
        reader = cv2.VideoCapture(str(path))
        try:
            if not reader.isOpened() or int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) != 41:
                return False
            if (int(reader.get(cv2.CAP_PROP_FRAME_WIDTH)), int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))) != (width, height):
                return False
            for _ in range(41):
                ok, frame = reader.read()
                if not ok or frame.shape != (height, width, 3):
                    return False
            return True
        finally:
            reader.release()

    def write_video(path, frames, *, width=224, height=496):
        if comparison_complete(path, width, height):
            return
        if path.exists():
            quarantine(path, out, 'incomplete_online_comparison')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + '.partial.mp4')
        with imageio.get_writer(str(temporary), fps=20, codec='libx264', quality=6, macro_block_size=None) as writer:
            for frame in frames:
                writer.append_data(frame)
        temporary.replace(path)

    def labeled(frame, title):
        canvas = Image.new('RGB', (224, 248), 'white')
        canvas.paste(Image.fromarray(frame), (0, 24))
        ImageDraw.Draw(canvas).text((4, 5), title, fill='black')
        return np.asarray(canvas)

    for pair in plan['pairs']:
        for observation in pair['observations']:
            time, name = observation['time'], observation['environment_id']
            state = load(out / 'adaptation' / pair['pair_id'] / f'step{time:02d}.json')
            states[(pair['pair_id'], time)] = state
            video = [r for r in measured if r['environment_id'] == name]
            actions = [r for r in decisions if r['environment_id'] == name]
            seen = set(observation['memory_sample_indices'])
            unseen = [r for r in video if metadata[int(r['sample_index'])]['source_sample_index'] not in seen]
            summary = dict(pair_id=pair['pair_id'], domain=pair['domain'], direction=pair['direction'],
                time=time, friction_mu=observation['friction_mu'],
                memory_old_regime_count=sum(index // 10 != observation['mu_index'] for index in seen),
                context_delta_l2=state['context_step_delta_l2'], **metric_summary(video, actions),
                unseen_action_count=len(unseen), unseen_action_ade_px=mean_finite([r['centroid_ade_px'] for r in unseen]))
            summaries.append(summary)
            columns = []
            for virtual in observation['evaluation_indices']:
                row = metadata[virtual]
                view = row['video'][0]
                source = view['data'] if isinstance(view, dict) else view
                if isinstance(source, (list, tuple)):
                    source = source[0]
                source = Path(source)
                if not source.is_absolute():
                    source = Path(plan['dataset_root']) / source
                actual = int(row['source_sample_index'])
                gt = read_video_frames(source, 65, 41)
                prediction = out / 'raw/online' / f'sample{virtual:04d}_episode{actual:06d}_frames0065-0105.mp4'
                predicted = read_video_frames(prediction, 0, 41)
                action = actual % 10
                column = [np.vstack([labeled(g, f'GT A{action} mu={observation["friction_mu"]:.4f}'),
                                     labeled(p, f'TTT t={time} A{action} rolling 1:2:4')]) for g, p in zip(gt, predicted)]
                write_video(out / 'comparisons' / f'{name}_action{action:02d}_gt_ttt.mp4', column)
                columns.append(column)
            write_video(out / 'grids' / f'{name}_all10_gt_ttt_2x5.mp4',
                (np.vstack([np.hstack([columns[a][t] for a in range(5)]),
                            np.hstack([columns[a][t] for a in range(5, 10)])]) for t in range(41)),
                width=1120, height=992)
    write_csv(out / 'assessment/metrics_by_pair_time.csv', summaries)
    by_time = []
    for time in range(1, 11):
        names = {o['environment_id'] for pair in plan['pairs'] for o in pair['observations'] if o['time'] == time}
        by_time.append(dict(time=time, phase='before_switch' if time <= 5 else 'after_switch',
            **metric_summary([r for r in measured if r['environment_id'] in names],
                             [r for r in decisions if r['environment_id'] in names])))
    write_csv(out / 'assessment/metrics_by_time.csv', by_time)
    table = load(out / 'protocol/active35.context_table.json')
    pca_plot(out / 'active_training_online_Z_pca.svg', table, states, plan['pairs'])
    for pair in plan['pairs']:
        pca_plot(out / f'{pair["pair_id"]}_online_Z_pca.svg', table, states, [pair])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="380">',
           '<rect width="1000" height="380" fill="white"/>', '<g font-family="sans-serif" font-size="12">']
    for panel, key, title in [(0, 'centroid_ade_px', 'ADE (pixels)'), (1, 'task_success_rate', 'Task success')]:
        left = 65 + panel * 480
        values = [r[key] for r in summaries if r[key] is not None]
        maximum = max(values + [1e-6]) * 1.08 if panel == 0 else 1.0
        svg.append(f'<text x="{left}" y="28">{title}; dashed line = friction switch</text>')
        svg.append(f'<path d="M{left},60 V310 H{left+390}" fill="none" stroke="#555"/>')
        svg.append(f'<path d="M{left+195},60 V310" stroke="#999" stroke-dasharray="5 4"/>')
        for pair_index, pair in enumerate(plan['pairs']):
            selected = [r for r in summaries if r['pair_id'] == pair['pair_id'] and r[key] is not None]
            points = ' '.join(f'{left+(r["time"]-1)*390/9:.2f},{310-r[key]/maximum*240:.2f}' for r in selected)
            shade = ['#2166ac', '#b2182b', '#4d9221', '#b35806'][pair_index]
            svg.append(f'<polyline points="{points}" fill="none" stroke="{shade}" stroke-width="2"/>')
            svg.append(f'<text x="{left+(pair_index%2)*200}" y="{342+(pair_index//2)*18}" fill="{shade}">{pair["pair_id"]} {pair["direction"]}</text>')
        for time in range(1, 11):
            svg.append(f'<text x="{left+(time-1)*390/9-3:.2f}" y="327">{time}</text>')
    svg.append('</g></svg>')
    atomic_text(out / 'metrics_over_observation_time.svg', '\n'.join(svg))
    save(out / 'assessment/summary.json', dict(overall=metric_summary(measured, decisions), by_time=by_time,
        pairs=plan['pairs'], all_ten_candidates_predicted=True, support_GT_used_for_selection=False,
        scope=plan['scope'], videos=400, grids=40))
    save(out / '.evaluation_complete', dict(plan_sha256=digest(plan), online_updates=40, predictions=400, grids=40))
    print('[online_evaluation_complete] ' + str(out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'infer', 'finish'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model-path', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.phase == 'prepare':
        prepare(out)
    elif args.phase == 'infer':
        infer(out, args.model_path, args.checkpoint)
    else:
        finish(out)


if __name__ == '__main__':
    main()
