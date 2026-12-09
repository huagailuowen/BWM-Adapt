#!/usr/bin/env python3
"""Paired support-quality ablation and an additional standard Event80 evaluation seed."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import csv
import html
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.evaluation.select_event80_informative_support import _choose_candidate, _measure_candidate
from wan_video_action.evaluation.io import write_json_atomic, write_jsonl_atomic

DATASET = Path('/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine')
REFERENCE = ROOT / 'data/push_box_bwm_event_tap_segmented80_10action_A500_offset160_stop_65_105_20260705/train.jsonl'
SOURCE_CONFIG = ROOT / 'tmp/run_configs/curc32r65ib2-nc015_88823.yaml'
SOURCE_TABLE = ROOT / 'outputs/curc32r65ib2-nc015_88823/step-7272.context_table.json'
ACTIVE = ROOT / 'configs/methods/event80/manifests/ours_88823_step7272_active35.yaml'
CHECKPOINT = ROOT / 'outputs/curc32r65ib2-nc015_88823/step-7272.safetensors'


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})


def prediction_name(index, row):
    return f'sample{index:04d}_episode{int(row["episode_index"]):06d}_frames0065-0105.mp4'


def select_groups(mode, groups, active, seed, extra_excluded=()):
    if mode == 'support_quality':
        high = []
        for target in (.08, .10, .12, .15, .18, .20):
            gid = min(groups, key=lambda g: abs(groups[g][0][1]['friction_mu'] - target))
            high.append(dict(mu_index=gid, regime='high_friction', requested_mu=target))
        low_pool = sorted(g for g in groups if groups[g][0][1]['friction_mu'] <= .03)
        chosen = [low_pool[int(round(x))] for x in np.linspace(0, len(low_pool) - 1, 6)]
        selected = high + [dict(mu_index=g, regime='low_friction', requested_mu=None) for g in chosen]
        if len({r['mu_index'] for r in selected}) != 12:
            raise ValueError('Expected twelve distinct stress-test environments')
        return selected, dict(strategy='Nearest requested high mu; six evenly spaced low-mu environments; no outcome filtering')
    original_excluded = {0, 20, 40, 59, 79, 1, 19, 37, 60, 78}
    excluded = original_excluded | set(extra_excluded)
    rng = np.random.default_rng(seed)
    selected, bins = [], {}
    for domain in ('id', 'ood'):
        pool = sorted(g for g in groups if g not in excluded and ((g in active) == (domain == 'id')))
        if len(pool) < 5:
            raise ValueError(f'Not enough remaining {domain} environments after exclusions')
        partitions = np.array_split(np.asarray(pool, dtype=int), 5)
        bins[domain] = [p.tolist() for p in partitions]
        for partition in partitions:
            selected.append(dict(mu_index=int(rng.choice(partition)), regime='standard', requested_mu=None))
    return selected, dict(strategy='One seeded random environment from each of five friction-rank strata per domain',
                          seed=seed, excluded_original_main_table_environments=sorted(original_excluded),
                          additional_excluded_environment_ids=sorted(set(extra_excluded)), sampling_bins=bins,
                          seed_kind='Evaluation environment sampling and generation seed; not an independent training seed')


def prepare(args):
    out = args.output_dir.resolve()
    protocol = out / 'protocol'
    manifest_path = protocol / 'experiment.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous['mode'] != args.mode or previous['seed'] != args.seed:
            raise ValueError('Existing experiment has different mode/seed; use a new output directory')
        print(f'[reuse_protocol] {out}', flush=True)
        return
    rows = read_rows(REFERENCE)
    for index, row in enumerate(rows):
        if int(row['episode_index']) != index or row['start_frame'] != 65 or row['end_frame'] != 105:
            raise ValueError('Expected original Event80 episode-indexed 65-105 metadata')
        row.pop('physical_context', None)
    groups = {}
    for index, row in enumerate(rows):
        groups.setdefault(int(row['mu_index']), []).append((index, row))
    active_ids = set(yaml.safe_load(ACTIVE.read_text())['selection']['active_environment_ids'])
    extra_excluded = [int(value.strip()) for value in args.exclude_environments.split(',') if value.strip()]
    selection, sampling = select_groups(args.mode, groups, active_ids, args.seed, extra_excluded)
    selected_indices = [i for e in selection for i, _ in groups[e['mu_index']]]
    tasks = [(rows[i], str(DATASET), 5, 3) for i in selected_indices]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        measured = list(executor.map(_measure_candidate, tasks))
    measured_by_index = {int(row['sample_index']): row for row in measured}
    arms = ['normal', 'poor'] if args.mode == 'support_quality' else ['normal']
    environments = []
    for selected in selection:
        gid = selected['mu_index']
        entries = groups[gid]
        if len(entries) != 10 or len({r['action_id'] for _, r in entries}) != 10:
            raise ValueError(f'Expected ten distinct actions for environment {gid}')
        normal, reason = _choose_candidate([measured_by_index[i] for i, _ in entries], 25., 60.)
        normal_index = int(normal['sample_index'])
        supports = {'normal': normal_index}
        if args.mode == 'support_quality':
            forced = (min if selected['regime'] == 'high_friction' else max)(entries, key=lambda item: float(item[1]['push_amplitude']))
            poor_index = int(forced[0])
            if measured_by_index[poor_index].get('error'):
                raise ValueError(f'The forced support failed decoding/tracking: {measured_by_index[poor_index]}')
            if poor_index == normal_index:
                raise ValueError(f'Normal and forced poor supports coincide in environment {gid}')
            supports['poor'] = poor_index
        all_indices = [i for i, _ in sorted(entries, key=lambda pair: pair[1]['action_id'])]
        common_queries = [i for i in all_indices if i not in set(supports.values())]
        expected_queries = 8 if args.mode == 'support_quality' else 9
        if len(common_queries) != expected_queries:
            raise ValueError('Unexpected common query count')
        support_info = {}
        for arm, index in supports.items():
            m = measured_by_index[index]
            support_info[arm] = dict(sample_index=index, action_id=rows[index]['action_id'],
                A=rows[index]['push_amplitude'], push_steps=rows[index]['push_steps'],
                displacement_px=m.get('final_displacement_px'), valid_endpoint=m.get('valid_endpoint'),
                visible_fraction=m.get('visible_fraction'), first_offscreen_window_frame=m.get('first_offscreen_window_frame'),
                reason=reason if arm == 'normal' else ('forced_minimum_A' if selected['regime'] == 'high_friction' else 'forced_maximum_A'))
        environments.append(dict(environment_id=f'mu_index_{gid}', mu_index=gid,
            friction_mu=float(entries[0][1]['friction_mu']), domain='id' if gid in active_ids else 'ood',
            regime=selected['regime'], requested_mu=selected['requested_mu'], all_indices=all_indices,
            supports=supports, common_query_indices=common_queries, support_info=support_info))
    protocol.mkdir(parents=True, exist_ok=True)
    write_jsonl_atomic(protocol / 'evaluation_metadata.jsonl', rows)
    write_jsonl_atomic(protocol / 'support_candidates.jsonl', measured)
    mu_by_id = {g: float(entries[0][1]['friction_mu']) for g, entries in groups.items()}
    active_mus = [mu_by_id[g] for g in sorted(active_ids)]
    table = json.loads(SOURCE_TABLE.read_text())
    records = [r for r in table['records'] if any(abs(float(r['friction_mu']) - mu) < 1e-6 for mu in active_mus)]
    if len(records) != 35:
        raise ValueError('Expected exactly 35 trained context entries')
    write_json_atomic(protocol / 'active35.context_table.json', dict(records=records, num_groups=35, context_shape=[35, 1, 32]))
    initial = np.mean([np.asarray(r['context'], dtype=float) for r in records], axis=0).reshape(-1)
    config = yaml.safe_load(SOURCE_CONFIG.read_text())
    config['dataset'].update(dataset_base_path=str(DATASET), dataset_metadata_path=str(protocol / 'evaluation_metadata.jsonl'))
    config['model']['model_paths'] = 'models/Wan2.2-TI2V-5B'
    config['physical_context']['physical_context_oracle_friction'] = False
    config['training']['seed'] = args.seed
    config['output'].update(ckpt_path=str(CHECKPOINT), output_path=str(out / 'raw/initial_z'))
    (protocol / 'inference_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    environment_text = [f"ARMS='{' '.join(arms)}'", f"ALL_INDICES={','.join(map(str, selected_indices))}",
                        f"ACTIVE_FRICTIONS={','.join(map(str, active_mus))}",
                        f"INITIAL_Z={','.join(format(v, '.12g') for v in initial)}"]
    for arm in arms:
        supports = [e['supports'][arm] for e in environments]
        transfer = ';'.join(str(e['supports'][arm]) + ':' + ','.join(str(i) for i in e['all_indices'] if i != e['supports'][arm]) for e in environments)
        environment_text += [f"{arm.upper()}_SUPPORTS={','.join(map(str, supports))}", f"{arm.upper()}_TRANSFER_MAP='{transfer}'"]
    (protocol / 'indices.env').write_text('\n'.join(environment_text) + '\n')
    experiment = dict(mode=args.mode, seed=args.seed, checkpoint=str(CHECKPOINT), dataset_root=str(DATASET),
        arms=arms, sampling=sampling, environments=environments, window=[65, 105],
        initial_context='Same mean of exactly 35 active training Z entries in every arm/environment',
        inner_steps=40, inner_lr_schedule='3.0:10,1.5:10,0.5:10,0.15:10',
        context_dtype='fp32', context_clamp=[0, 1], context_reg_weight=.001,
        physical_labels='Grouping and diagnostics only; no friction input to the model or support objective',
        primary_query_policy='Exclude both support actions, identical eight queries across arms' if args.mode == 'support_quality' else 'Original main-table K=1 plus nine disjoint queries',
        action_selection_policy='All eight common candidate outcomes are model predictions; no observed-support GT candidate' if args.mode == 'support_quality' else 'Original observed-support endpoint plus nine model-predicted query endpoints',
        support_selection_uses_gt=True, normal_support_selection='Original 25-60 px visible endpoint criterion, nearest 42.5 px',
        target_config='Unmodified Event80 target rectangles and original per-target selection/success policies',
        low_mu_censoring='Record actual offscreen status; do not assume leaving the image means a physical table exit or stop')
    write_json_atomic(manifest_path, experiment)
    write_csv(protocol / 'support_comparison.csv', [dict(mu_index=e['mu_index'], friction_mu=e['friction_mu'], domain=e['domain'], regime=e['regime'], arm=arm, **e['support_info'][arm]) for e in environments for arm in arms])
    print(json.dumps(dict(mode=args.mode, seed=args.seed, output=str(out), sampling=sampling,
                         environments=[{k: e[k] for k in ('mu_index', 'friction_mu', 'domain', 'regime', 'support_info')} for e in environments]), indent=2), flush=True)


def prediction_path(out, environment, arm, index, row):
    name = prediction_name(index, row)
    if arm == 'initial_z':
        return out / 'raw/initial_z' / name
    support = environment['supports'][arm]
    if index == support:
        return out / 'arms' / arm / 'raw/support' / name
    return out / 'arms' / arm / 'transfer/raw' / f'source{support:04d}_mu{row["friction_mu"]:.6f}' / name


def index_predictions(out):
    manifest = json.loads((out / 'protocol/experiment.json').read_text())
    metadata = read_rows(out / 'protocol/evaluation_metadata.jsonl')
    methods = ['initial_z'] + manifest['arms']
    environments = []
    for e in manifest['environments']:
        for arm in methods:
            for index in e['all_indices']:
                prediction = prediction_path(out, e, arm, index, metadata[index])
                if not prediction.is_file():
                    raise FileNotFoundError(prediction)
                destination = out / 'methods' / arm / 'predictions' / prediction_name(index, metadata[index])
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.is_symlink():
                    if destination.resolve() != prediction.resolve():
                        raise ValueError(f'Conflicting prediction link: {destination}')
                elif destination.exists():
                    raise ValueError(f'Refusing to replace an existing prediction: {destination}')
                else:
                    destination.symlink_to(prediction)
        supports = [] if manifest['mode'] == 'support_quality' else [e['supports']['normal']]
        environments.append(dict(environment_id=e['environment_id'], mu_index=e['mu_index'],
            friction_mu=e['friction_mu'], domain=e['domain'], support_indices=supports,
            query_indices=e['common_query_indices']))
    protocol = dict(evaluation_id=f'event80_{manifest["mode"]}_seed{manifest["seed"]}',
                    support_size=0 if manifest['mode'] == 'support_quality' else 1,
                    protocol=manifest['primary_query_policy'], environments=environments)
    write_json_atomic(out / 'protocol/primary_manifest.json', protocol)
    config = yaml.safe_load((ROOT / 'configs/evaluation/event80/informative_support_complete_benchmark.yaml').read_text())
    config.update(benchmark_root=str(out), protocol_path=str(out / 'protocol/primary_manifest.json'),
        metadata_path=str(out / 'protocol/evaluation_metadata.jsonl'), dataset_root=str(DATASET),
        output_root=str(out / 'assessment'), methods={arm: f'methods/{arm}' for arm in methods},
        use_model_predictions_for_support=manifest['mode'] == 'support_quality')
    (out / 'protocol/evaluation_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    print(f'[index] methods={methods} common queries={sum(len(e["query_indices"]) for e in environments)}', flush=True)


def plot_contexts(out, manifest):
    from scripts.analyze_context_endpoints_active_pca import PALETTE
    table = json.loads((out / 'protocol/active35.context_table.json').read_text())['records']
    mus = np.asarray([r['friction_mu'] for r in table], dtype=float)
    z = np.asarray([np.asarray(r['context']).reshape(-1) for r in table], dtype=float)
    center = z.mean(axis=0)
    _, singular, components = np.linalg.svd(z - center, full_matrices=False)
    training = (z - center) @ components[:2].T
    if np.corrcoef(mus, training[:, 0])[0, 1] < 0:
        components[0] *= -1
        training[:, 0] *= -1
    variance = singular ** 2 / np.sum(singular ** 2)
    endpoints = []
    for arm in manifest['arms']:
        trajectory = read_rows(out / 'arms' / arm / 'context_trajectory.jsonl')
        grouped = {}
        for row in trajectory:
            grouped.setdefault(int(row['sample_index']), []).append(row)
        for e in manifest['environments']:
            support = e['supports'][arm]
            history = sorted(grouped[support], key=lambda r: int(r['inner_step']))
            if int(history[-1]['inner_step']) != 40:
                raise ValueError(f'Incomplete context trajectory: {arm}, {support}')
            start = np.asarray(history[0]['context_flat'], dtype=float)
            final = np.asarray(history[-1]['context_flat'], dtype=float)
            xy = (final - center) @ components[:2].T
            distances = np.linalg.norm(z - final, axis=1)
            nearest = int(np.argmin(distances))
            endpoints.append(dict(arm=arm, mu_index=e['mu_index'], friction_mu=e['friction_mu'],
                domain=e['domain'], regime=e['regime'], support_index=support,
                context_delta_l2=float(np.linalg.norm(final - start)),
                nearest_training_mu=float(mus[nearest]), nearest_training_l2=float(distances[nearest]),
                pc1=float(xy[0]), pc2=float(xy[1])))
    write_csv(out / 'context_endpoints.csv', endpoints)
    points = np.concatenate((training, np.array([[r['pc1'], r['pc2']] for r in endpoints]), np.zeros((1, 2))))
    lo, hi = points.min(axis=0), points.max(axis=0)
    pad = np.maximum(hi - lo, 1e-6) * .10
    lo -= pad; hi += pad
    sx = lambda x: 90 + (x - lo[0]) / (hi[0] - lo[0]) * 990
    sy = lambda y: 650 - (y - lo[1]) / (hi[1] - lo[1]) * 530
    color = lambda mu: PALETTE[int(round(np.clip((mu - mus.min()) / (mus.max() - mus.min()), 0, 1) * (len(PALETTE) - 1)))]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="800" viewBox="0 0 1200 800">',
        '<rect width="1200" height="800" fill="#fbfaf6"/>',
        '<style>text{font-family:DejaVu Sans,sans-serif;fill:#25313a}</style>',
        '<text x="600" y="40" text-anchor="middle" font-size="23">Event80 support quality: training and inference Z</text>',
        '<text x="600" y="75" text-anchor="middle">PCA fitted on the same 35 active training contexts; color: low mu (blue) to high mu (red)</text>']
    order = np.argsort(mus)
    path = ' '.join(f'{sx(training[i,0]):.2f},{sy(training[i,1]):.2f}' for i in order)
    svg.append(f'<polyline points="{path}" fill="none" stroke="#918a80" stroke-dasharray="6 5"/>')
    for mu, xy in zip(mus, training):
        svg.append(f'<circle cx="{sx(xy[0]):.2f}" cy="{sy(xy[1]):.2f}" r="5.5" fill="{color(mu)}" stroke="white"><title>training time Z, mu={mu:g}</title></circle>')
    for row in endpoints:
        x, y = sx(row['pc1']), sy(row['pc2'])
        coordinates = f'{x:.2f},{y-9:.2f} {x-8:.2f},{y+7:.2f} {x+8:.2f},{y+7:.2f}' if row['arm'] == 'normal' else f'{x:.2f},{y+9:.2f} {x-8:.2f},{y-7:.2f} {x+8:.2f},{y-7:.2f}'
        tooltip = html.escape(f'inference time Z, {row["arm"]} support, env={row["mu_index"]}, mu={row["friction_mu"]:g}')
        svg.append(f'<polygon points="{coordinates}" fill="{color(row["friction_mu"])}" stroke="#111827" stroke-width="1.6"><title>{tooltip}</title></polygon>')
    x, y = sx(0), sy(0)
    svg += [f'<path d="M{x-5:.2f},{y-5:.2f} L{x+5:.2f},{y+5:.2f} M{x-5:.2f},{y+5:.2f} L{x+5:.2f},{y-5:.2f}" stroke="#555" stroke-width="2"/>',
        f'<text x="600" y="705" text-anchor="middle">PC1 ({variance[0]:.1%})</text>',
        f'<text x="25" y="390" transform="rotate(-90 25 390)" text-anchor="middle">PC2 ({variance[1]:.1%})</text>',
        '<circle cx="90" cy="750" r="6" fill="#2463eb"/><text x="105" y="755">training time Z</text>',
        '<polygon points="340,740 332,756 348,756" fill="#dc2626" stroke="black"/><text x="360" y="755">normal support</text>',
        '<polygon points="610,758 602,742 618,742" fill="#dc2626" stroke="black"/><text x="630" y="755">poor support</text>',
        '<text x="900" y="755">x: initial mean Z</text>', '</svg>']
    (out / 'active_training_inference_z_pca.svg').write_text('\n'.join(svg) + '\n')


def finish(out):
    import cv2
    import imageio_ffmpeg
    from scripts.evaluation.evaluate_event80_benchmark import VIDEO_METRICS, action_statistics
    from wan_video_action.evaluation.io import read_video_frames

    cv2.setNumThreads(1)
    manifest = json.loads((out / 'protocol/experiment.json').read_text())
    metadata = read_rows(out / 'protocol/evaluation_metadata.jsonl')
    methods = ['initial_z'] + manifest['arms']
    loaded = {}
    for method in methods:
        base = out / 'assessment/methods' / method
        loaded[method] = dict(queries=read_rows(base / 'video_object_per_query.jsonl'),
            environments={r['environment_id']: r for r in read_rows(base / 'video_object_per_environment.jsonl')},
            decisions=read_rows(base / 'action_decisions.jsonl'))
        write_csv(base / 'video_object_per_query.csv', loaded[method]['queries'])
    environment_rows = []
    for e in manifest['environments']:
        row = {k: e[k] for k in ('mu_index', 'friction_mu', 'domain', 'regime')}
        for arm in manifest['arms']:
            row.update({f'{arm}_support_{k}': v for k, v in e['support_info'][arm].items()})
        for method in methods:
            video = loaded[method]['environments'][e['environment_id']]
            row.update({f'{method}_{k}': video[k] for k in VIDEO_METRICS})
            decisions = [r for r in loaded[method]['decisions'] if r['environment_id'] == e['environment_id']]
            row.update({f'{method}_action_{k}': v for k, v in action_statistics(decisions).items()})
        environment_rows.append(row)
    write_csv(out / 'assessment/full_metrics_per_environment.csv', environment_rows)
    subsets = {'all': manifest['environments']}
    for regime in sorted({e['regime'] for e in manifest['environments']}):
        subsets[f'regime:{regime}'] = [e for e in manifest['environments'] if e['regime'] == regime]
    for domain in ('id', 'ood'):
        subsets[f'domain:{domain}'] = [e for e in manifest['environments'] if e['domain'] == domain]
    aggregate = []
    for name, environments in subsets.items():
        wanted = {e['environment_id'] for e in environments}
        for method in methods:
            query = [r for r in loaded[method]['queries'] if r['environment_id'] in wanted]
            row = dict(subset=name, method=method, environment_count=len(wanted), query_count=len(query))
            for metric in VIDEO_METRICS:
                values = [r[metric] for r in query if r.get(metric) is not None]
                row[metric] = float(np.mean(values)) if values else None
            row.update({'action_' + k: v for k, v in action_statistics([r for r in loaded[method]['decisions'] if r['environment_id'] in wanted]).items()})
            aggregate.append(row)
    write_csv(out / 'assessment/full_metrics_by_subset.csv', aggregate)
    if 'poor' in loaded:
        normal = {r['sample_index']: r for r in loaded['normal']['queries']}
        poor = {r['sample_index']: r for r in loaded['poor']['queries']}
        if set(normal) != set(poor):
            raise ValueError('Normal and poor supports were not evaluated on identical queries')
        write_json_atomic(out / 'assessment/paired_query_comparison.json', dict(
            query_count=len(normal), poor_has_larger_ADE=sum(poor[i]['centroid_ade_px'] > normal[i]['centroid_ade_px'] for i in normal),
            poor_has_smaller_ADE=sum(poor[i]['centroid_ade_px'] < normal[i]['centroid_ade_px'] for i in normal)))

    comparisons, grids = out / 'comparisons', out / 'grids'
    comparisons.mkdir(exist_ok=True); grids.mkdir(exist_ok=True)
    def labelled(video, text):
        result = np.pad(video, ((0, 0), (24, 0), (0, 0), (0, 0)))
        for frame in result:
            cv2.putText(frame, text, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
        return result
    def save(path, frames, size):
        if path.is_file():
            return
        temp = path.with_name(f'.{path.stem}.partial.mp4')
        writer = imageio_ffmpeg.write_frames(str(temp), size=size, fps=20, codec='libx264', quality=6,
            macro_block_size=1, ffmpeg_log_level='error', output_params=['-threads', '2'])
        try:
            writer.send(None)
            for frame in frames:
                writer.send(np.ascontiguousarray(frame))
        finally:
            writer.close()
        temp.replace(path)
    def render(e):
        indices = list(dict.fromkeys(list(e['supports'].values()) + e['common_query_indices']))
        if len(indices) != 10:
            raise ValueError('Expected two-support-plus-eight-query or one-support-plus-nine-query grid')
        clips = []
        for index in indices:
            row = metadata[index]
            gt = np.concatenate([read_video_frames(DATASET / p, 65, 41) for p in row['video']], axis=2)
            support_labels = [arm for arm in manifest['arms'] if e['supports'][arm] == index]
            role = '+'.join(support_labels) + ' support (diagnostic)' if support_labels else 'common query'
            panels = [labelled(gt, f'GT mu={e["friction_mu"]:.5f} A={row["push_amplitude"]:.2f} {role}')]
            for arm in methods:
                prediction = read_video_frames(prediction_path(out, e, arm, index, row))
                if prediction.shape != gt.shape or len(prediction) != 41:
                    raise ValueError(f'Prediction shape mismatch: {arm}, {index}')
                panels.append(labelled(prediction, 'Initial mean Z (no TTT)' if arm == 'initial_z' else f'TTT: {arm} support'))
            clip = np.concatenate(panels, axis=1)
            clips.append(clip)
            save(comparisons / f'{e["domain"]}_mu{e["friction_mu"]:.6f}_sample{index:04d}_gt_initial_normal_poor.mp4',
                 iter(clip), (clip.shape[2], clip.shape[1]))
        height, width = clips[0].shape[1:3]
        frames = (np.concatenate((np.concatenate([v[t] for v in clips[:5]], axis=1),
                                  np.concatenate([v[t] for v in clips[5:]], axis=1)), axis=0) for t in range(41))
        path = grids / f'grid_{e["regime"]}_{e["domain"]}_mu{e["friction_mu"]:.6f}_2x5.mp4'
        save(path, frames, (5 * width, 2 * height))
        print(f'[grid] {path}', flush=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(render, manifest['environments']))
    plot_contexts(out, manifest)
    write_json_atomic(out / 'evaluation_summary.json', dict(mode=manifest['mode'], seed=manifest['seed'],
        query_count=sum(len(e['common_query_indices']) for e in manifest['environments']),
        environment_count=len(manifest['environments']), comparison_count=10 * len(manifest['environments']),
        grid_count=len(manifest['environments']), metrics=aggregate))
    (out / '.evaluation_complete').write_text('Raw rollouts, paired/standard metrics, comparisons, grids, and contexts complete.\n')
    print(json.dumps([r for r in aggregate if r['subset'] == 'all'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'index', 'finish'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--mode', choices=('support_quality', 'standard_seed'), default='support_quality')
    parser.add_argument('--seed', type=int, default=20260708)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--exclude-environments', default='', help='Additional environment IDs to exclude from standard-seed sampling.')
    args = parser.parse_args()
    if args.phase == 'prepare':
        prepare(args)
    elif args.phase == 'index':
        index_predictions(args.output_dir.resolve())
    else:
        finish(args.output_dir.resolve())
