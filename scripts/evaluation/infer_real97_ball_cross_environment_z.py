#!/usr/bin/env python3
"""Fix a Ball query and vary only the training or adapted environment Z."""

import argparse
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from real97_trial_common import ROOT, read_jsonl, require_compute, write_json
from infer_real97_reference_trial import stage, write_video


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def freeze(source, destination):
    data = Path(source).read_bytes()
    destination = Path(destination)
    if destination.exists():
        if destination.read_bytes() != data:
            raise RuntimeError(f"Frozen input changed: {source}")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.partial')
        temporary.write_bytes(data)
        temporary.replace(destination)
    return hashlib.sha256(data).hexdigest()


def array(value):
    if hasattr(value, 'detach'):
        value = value.detach().float().cpu().numpy()
    return np.ascontiguousarray(value)


def digest(value):
    value = array(value)
    return hashlib.sha256(str((value.shape, value.dtype)).encode() + value.tobytes()).hexdigest()


def input_signature(sample):
    return {'video_sha256': digest(sample['video']), 'action_sha256': digest(sample['action'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    cli = parser.parse_args()
    require_compute()
    import torch
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Exactly one usable allocated GPU is required')
    config = json.loads(cli.config.read_text())
    output = cli.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen = output / 'input_manifest'
    hashes = {'experiment.json': freeze(cli.config, frozen / 'experiment.json')}
    prepared, source = resolve(config['prepared']), resolve(config['source_inference'])
    for relative in ('plan.json', 'query.jsonl', 'support.jsonl', 'stage_files.txt',
                     'reference/training_config.yaml', 'reference/action_stats.json',
                     'reference/context_table.json'):
        hashes[relative] = freeze(prepared / relative, frozen / relative)
    plan = json.loads((frozen / 'plan.json').read_text())
    setting = plan['setting']
    if plan['task'] != 'ball' or any(setting[key] != config[key] for key in
            ('model_step', 'table_step', 'num_frames', 'frame_stride', 'height', 'width', 'action_type')):
        raise RuntimeError('Wrong model/table or recorded Ball input contract')
    rows, supports = read_jsonl(frozen / 'query.jsonl'), read_jsonl(frozen / 'support.jsonl')
    anchor = config['anchor']
    index = int(anchor['query_index'])
    row = rows[index]
    if any(row.get(key) != value for key, value in anchor.items() if key != 'query_index'):
        raise RuntimeError('Anchor does not match the frozen factual query')
    order = config['environment_order']
    environments = {env['environment']: env for env in plan['environments']}
    if set(order) != set(environments) or len(order) != len(set(order)):
        raise RuntimeError('Missing or duplicate physical environments')
    table = json.loads((frozen / 'reference/context_table.json').read_text())
    if len(table['records']) != config['training_latent_count']:
        raise RuntimeError('Expected both training replicas for every environment')
    latent_values, latent_sources = {}, {}
    for name in order:
        env = environments[name]
        candidates = [r for r in table['records'] if r['environment'] == name
                      and r['replica'] == config['stage1_replica']]
        if len(candidates) != 1 or float(candidates[0]['friction_mu']) != float(env['environment_index']):
            raise RuntimeError(f'Incorrect Stage1 replica mapping: {name}')
        state_path = source / 'contexts' / (name + '.json')
        relative = Path('contexts') / state_path.name
        hashes[str(relative)] = freeze(state_path, frozen / relative)
        state = json.loads((frozen / relative).read_text())
        if (state['model_step'], state['table_step']) != (config['model_step'], config['table_step']):
            raise RuntimeError(f'Stage2 model/table mismatch: {name}')
        if state['support_indices'] != env['support_indices']:
            raise RuntimeError(f'Stage2 Support identity mismatch: {name}')
        if [point['inner_step'] for point in state['trajectory']] != list(range(41)):
            raise RuntimeError(f'Incomplete saved SIM-LR adaptation: {name}')
        support_rows = [supports[i] for i in env['support_indices']]
        if any(r['dataset_split'] != 'train' or r['environment'] != name for r in support_rows):
            raise RuntimeError(f'Support split/environment mismatch: {name}')
        if name == row['environment'] and row['episode_index'] in {r['episode_index'] for r in support_rows}:
            raise RuntimeError('Anchor query overlaps its environment Support')
        latent_values[name] = {}
        for kind, values in (('stage1', candidates[0]['context']), ('stage2', state['context'])):
            value = np.asarray(values, dtype=np.float32).reshape(-1)
            if value.shape != (config['latent_dim'],) or not np.isfinite(value).all():
                raise RuntimeError(f'Invalid {kind} Z: {name}')
            latent_values[name][kind] = value
        latent_sources[name] = {
            'stage1_source_group_id': candidates[0]['source_virtual_group_id'],
            'stage1_replica': config['stage1_replica'], 'stage2_source': str(state_path.resolve()),
            'support_indices': env['support_indices'], 'support_rows': support_rows,
        }
    print('[frozen_inputs] ' + json.dumps({'anchor': anchor, 'environments': order,
          'model_step': config['model_step'], 'table_step': config['table_step']}), flush=True)
    _, runtime, checkpoint = stage(prepared, output)
    sys.path.insert(0, str(ROOT / 'scripts'))
    import infer_stage2_ttt as ttt
    from infer import build_infer_dataset, build_pipeline, prepare_sample_for_rollout, _run_autoregressive
    from wan_video_action.utils import save_video, set_global_seed

    sys.argv = ['infer_stage2_ttt', '--config', str(runtime), '--stage2_ckpt_path', str(checkpoint),
                '--support_metadata_path', str(frozen / 'support.jsonl')]
    args = ttt.parse_args()
    if any(getattr(args, key) != config[key] for key in
           ('num_frames', 'frame_stride', 'height', 'width', 'action_type', 'action_dim', 'num_history_frames')):
        raise RuntimeError('Training/inference video/action contract differs')
    args.dataset_metadata_path = str(frozen / 'query.jsonl')
    args.action_stat_path = str(frozen / 'reference/action_stats.json')
    args.num_inference_steps = int(config['num_inference_steps'])
    args.cfg_scale = float(config['cfg_scale'])
    args.fps = float(config['fps'])
    args.seed = int(config['seed'])
    if args.video_light_augmentation_enabled or args.physical_context_dim != config['latent_dim']:
        raise RuntimeError('Unexpected augmentation or latent dimension')
    dataset = build_infer_dataset(args)
    sample = dataset[index]
    shape = (1, 3, config['num_frames'], config['height'], config['width'])
    if tuple(sample['video'].shape) != shape or tuple(np.shape(sample['action'])) != (1, config['num_frames'], config['action_dim']):
        raise RuntimeError('Loaded sample shape differs from the recorded input contract')
    signature = input_signature(sample)
    np.save(frozen / 'fixed_normalized_action.npy', array(sample['action']))
    np.save(frozen / 'fixed_initial_frame.npy', array(sample['video'])[:, :, :1])
    write_json(output / 'selection.json', {'query_index': index, 'row': row, 'selection': config['anchor_selection'],
               'chosen_before_new_predictions': True, 'input_signature': signature})
    set_global_seed(args.seed)
    pipe = build_pipeline(args)
    ttt._freeze_pipe(pipe)
    latents = {name: {kind: torch.as_tensor(value, dtype=torch.float32, device=pipe.device).reshape(1, -1)
                     for kind, value in values.items()} for name, values in latent_values.items()}
    write_json(output / 'latent_provenance.json', {
        'source_inference': str(source.resolve()), 'prepared': str(prepared.resolve()),
        'checkpoint_source': str((prepared / 'reference/model.safetensors').resolve()),
        'model_step': config['model_step'], 'table_step': config['table_step'], 'input_sha256': hashes,
        'column_order': order, 'latent_sources': latent_sources,
        'latents': {name: {kind: value.tolist() for kind, value in values.items()} for name, values in latent_values.items()},
        'same_initial_frame_actions_seed': True, 'seed': args.seed, 'input_signature': signature,
        'stage2_refitted': False, 'query_GT_used_for_adaptation': False, 'formal_metrics': False,
    })
    key = f"q{index:04d}_{row['environment']}_{row['dataset_split']}_L{row['action_level']:02d}_ep{row['episode_index']:06d}"
    gt_path = output / 'raw/gt' / (key + '.mp4')
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    if not gt_path.exists():
        save_video(sample['video'], output_path=str(gt_path), fps=args.fps, quality=8)
    paths, completed = {}, []
    for name in order:
        for kind in ('stage1', 'stage2'):
            path = output / 'raw' / kind / name / (key + '.mp4')
            marker = output / 'completed' / (kind + '_' + name + '.json')
            identity = {'environment': name, 'kind': kind, 'seed': args.seed,
                        'input_signature': signature, 'z_sha256': digest(latent_values[name][kind])}
            if marker.exists():
                saved = json.loads(marker.read_text())
                if any(saved.get(k) != v for k, v in identity.items()) or not path.exists():
                    raise RuntimeError('Completed rollout differs from this experiment')
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                set_global_seed(args.seed)
                rollout = prepare_sample_for_rollout(copy.deepcopy(sample), index, pipe, args)
                rollout.update(physical_context=latents[name][kind].clone(), output_path=str(path))
                set_global_seed(args.seed)
                _run_autoregressive(pipe, rollout, args)
                frames = imageio.mimread(str(path))
                if len(frames) != config['num_frames'] or any(np.shape(frame) != (config['height'], config['width'], 3) for frame in frames):
                    raise RuntimeError(f'Incorrect generated frame count or geometry: {path}')
                if input_signature(sample) != signature:
                    raise RuntimeError('Fixed video/action inputs were mutated')
                write_video(path, frames, args.fps)
                write_json(marker, {**identity, 'path': str(path), 'matches_factual_environment': name == row['environment']})
            paths[(kind, name)] = path
            completed.append({'environment': name, 'method': kind, 'path': str(path)})
            write_json(output / 'progress.json', {'completed_rollouts': completed, 'planned_rollouts': 2 * len(order)})
            print(f'[rollout_done] {kind} Z={name}', flush=True)
    gt = imageio.mimread(str(gt_path))
    videos = {identifier: imageio.mimread(str(path)) for identifier, path in paths.items()}
    if len(gt) != config['num_frames'] or any(len(v) != len(gt) for v in videos.values()):
        raise RuntimeError('Grid inputs have unequal frame counts')
    palette = np.asarray([[59, 76, 192], [141, 176, 254], [228, 217, 210], [243, 151, 120], [180, 4, 38]], dtype=float)
    colors = {}
    maximum = max(config['environment_physical_values'])
    for name, value in zip(order, config['environment_physical_values']):
        position = float(value) / maximum * (len(palette) - 1)
        lo, hi = int(np.floor(position)), min(int(np.floor(position)) + 1, len(palette) - 1)
        colors[name] = tuple(int(round(v)) for v in palette[lo] * (1 - (position - lo)) + palette[hi] * (position - lo))

    def cell(frame, label, color, matched=False):
        image = Image.new('RGB', (config['width'], config['height'] + 24), 'white')
        image.paste(Image.fromarray(np.asarray(frame, dtype=np.uint8)), (0, 24))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width - 1, 23), fill=color)
        draw.text((4, 5), label, fill='white')
        if matched:
            draw.rectangle((0, 0, image.width - 1, image.height - 1), outline='black', width=3)
        return np.asarray(image)

    def grid_frame(frame_index):
        strips = [np.hstack([cell(gt[frame_index], 'GT source ball-2 | factual reference', (75, 75, 75)) for _ in order])]
        for kind in ('stage1', 'stage2'):
            strips.append(np.hstack([cell(videos[(kind, name)][frame_index], f'{kind} Z | {name}', colors[name],
                                          name == row['environment']) for name in order]))
        body = np.vstack(strips)
        image = Image.new('RGB', (body.shape[1], body.shape[0] + 48), 'white')
        image.paste(Image.fromarray(body), (0, 48))
        draw = ImageDraw.Draw(image)
        draw.text((8, 7), f"Ball model/table 6500 | fixed {row['environment']} test ep{row['episode_index']} Level {row['action_level']} | seed {args.seed}", fill='black')
        draw.text((8, 25), 'Same initial frame and full action sequence; only Z changes. Black border: factual environment. Other Z columns have no paired GT.', fill='black')
        return np.asarray(image)

    grid_path = output / 'grids' / (key + '_gt_stage1_stage2_cross_environment_Z.mp4')
    write_video(grid_path, (grid_frame(i) for i in range(len(gt))), args.fps)
    preview = output / 'previews'
    preview.mkdir(exist_ok=True)
    for label, position in (('first', 0), ('middle', len(gt) // 2), ('last', len(gt) - 1)):
        Image.fromarray(grid_frame(position)).save(preview / (label + '.png'))
    write_json(output / 'inference_complete.json', {
        'model_step': config['model_step'], 'table_step': config['table_step'], 'queries': 1,
        'anchor': anchor, 'latent_environments': len(order), 'predicted_videos': len(completed),
        'grid_layout': '3 rows x 8 columns', 'grid': str(grid_path), 'raw_gt': str(gt_path),
        'new_stage2_adaptations': 0, 'fixed_input_signature': signature, 'seed': args.seed,
        'off_environment_columns_have_paired_GT': False, 'formal_metrics': False,
    })
    print('[inference_complete] ' + str(output), flush=True)


if __name__ == '__main__':
    main()
