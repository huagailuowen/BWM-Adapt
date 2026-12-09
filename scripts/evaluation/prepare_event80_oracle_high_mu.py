#!/usr/bin/env python3
"""Evaluate the raw-mu Oracle on the Event80-compatible high-friction extension."""
import argparse
import csv
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
DATASET = Path('/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_mu023_025_028_030_fric80_9action_hidden_lerobot_2026-07-16_hai-machine')
TRAIN = ROOT / 'outputs/method_benchmarks/pushbox_friction_event80/oracle_mu_z32_train_job_159466'
VIEWS = ('observation.images.image', 'observation.images.wrist_image')


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(out):
    checkpoint = TRAIN / 'checkpoints/step-6622.safetensors'
    if not checkpoint.is_file() or not checkpoint.with_name(f'.{checkpoint.name}.complete').is_file():
        raise RuntimeError(f'Missing completed checkpoint: {checkpoint}')
    source = read_rows(DATASET / 'hidden_straight_lerobot/meta/push_box_episode_metadata.jsonl')
    source.sort(key=lambda record: int(record['episode_index']))
    if [int(row['episode_index']) for row in source] != list(range(36)):
        raise ValueError('Expected exactly 36 contiguous source episodes')
    groups = {}
    metadata = []
    for index, row in enumerate(source):
        mu = float(row['mu'])
        aid = int(row['action_id'])
        groups.setdefault(mu, []).append(index)
        metadata.append(dict(
            sample_id=f'high_mu:ep{index:06d}:frames0065-0105', episode_index=index,
            case_id=row['case_id'], mu_index=int(row['mu_index']), friction_mu=mu,
            action_id=aid, push_amplitude=float(row['A']), push_steps=int(row['push_steps']),
            push_start=70, profile_area=float(row['profile_area']), physical_context=[mu],
            start_frame=65, end_frame=105, length=41, valid_frames=41, pad_short=False,
            chunk_type='push_65_105', source_dataset='hidden_straight_lerobot',
            task='libero_push_box_high_friction_oracle',
            prompt='observe how the cream cheese box slides after a short robot push on the table; no target is shown',
            action=f'hidden_straight_lerobot/data/chunk-000/episode_{index:06d}.parquet',
            video=[f'hidden_straight_lerobot/videos/chunk-000/{view}/episode_{index:06d}.mp4' for view in VIEWS]))
    if sorted(groups) != [.23, .25, .28, .3] or any(len(indices) != 9 for indices in groups.values()):
        raise ValueError(f'Unexpected friction groups: {groups}')
    expected_actions = [0, 1, 2, 3, 4, 5, 6, 8, 9]
    for indices in groups.values():
        if sorted(metadata[i]['action_id'] for i in indices) != expected_actions:
            raise ValueError('Expected the nine source Event80 actions, omitting only action 7 / A=.34')
    protocol = dict(
        evaluation_id='event80_oracle_high_mu_023_025_028_030_all9_v1', support_size=0,
        protocol='All nine candidate outcomes are model predictions; no support or query GT is used to select an action.',
        training_friction_max=.2, normalization='raw mu / 0.25 without clipping',
        environments=[dict(environment_id=f'high_mu_{mu:.2f}', mu_index=metadata[indices[0]]['mu_index'],
                           friction_mu=mu, domain='ood', support_indices=[], query_indices=indices)
                      for mu, indices in sorted(groups.items())])
    (out / 'protocol').mkdir(parents=True, exist_ok=True)
    (out / 'raw/predictions').mkdir(parents=True, exist_ok=True)
    metadata_path = out / 'protocol/evaluation_metadata.jsonl'
    metadata_path.write_text(''.join(json.dumps(row) + '\n' for row in metadata))
    (out / 'protocol/support_query_manifest.json').write_text(json.dumps(protocol, indent=2))
    config = yaml.safe_load((TRAIN / 'launch_config.yaml').read_text())
    if not config['physical_context'].get('physical_context_oracle_friction'):
        raise ValueError('The checkpoint configuration must enable the raw-mu Oracle mapper')
    config['dataset'].update(dataset_base_path=str(DATASET), dataset_metadata_path=str(metadata_path))
    config['model']['model_paths'] = str(ROOT / 'models/Wan2.2-TI2V-5B')
    config['output'].update(ckpt_path=str(checkpoint), output_path=str(out / 'raw/predictions'), resume_from=None)
    (out / 'protocol/inference_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    evaluation = yaml.safe_load((ROOT / 'configs/evaluation/event80/informative_support_complete_benchmark.yaml').read_text())
    evaluation.update(benchmark_root=str(out), protocol_path=str(out / 'protocol/support_query_manifest.json'),
                      metadata_path=str(metadata_path), dataset_root=str(DATASET), output_root=str(out / 'assessment'),
                      methods={'oracle_mu_z32': 'raw'}, use_model_predictions_for_support=True)
    (out / 'protocol/evaluation_config.yaml').write_text(yaml.safe_dump(evaluation, sort_keys=False))
    provenance = dict(checkpoint=str(checkpoint), step=6622, dataset=str(DATASET),
                      frictions=sorted(groups), actions=expected_actions, samples=len(metadata),
                      frames=[65, 105], seed=20260708, num_inference_steps=25, cfg_scale=1,
                      oracle_raw_friction=True, inner_loop=False, input_mu_clipped=False,
                      candidate_outcomes='all model predictions; no observed-support GT candidate',
                      note='All four coefficients exceed the original training maximum .2. '
                           'The extension has nine actions rather than ten. '
                           'Unreachable targets remain reported and are excluded from the legacy headline denominator.')
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2), flush=True)


def finish(out):
    import cv2
    import imageio_ffmpeg
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from wan_video_action.evaluation.io import read_video_frames

    cv2.setNumThreads(1)
    protocol = json.loads((out / 'protocol/support_query_manifest.json').read_text())
    metadata = read_rows(out / 'protocol/evaluation_metadata.jsonl')
    predictions = {}
    for path in (out / 'raw/predictions').glob('sample*.mp4'):
        index = int(path.name.split('_', 1)[0].removeprefix('sample'))
        if index in predictions:
            raise ValueError(f'Duplicate prediction at {index}')
        predictions[index] = path
    comparisons, grids = out / 'comparisons', out / 'grids'
    comparisons.mkdir(exist_ok=True)
    grids.mkdir(exist_ok=True)

    def labelled(video, title):
        result = np.pad(video, ((0, 0), (24, 0), (0, 0), (0, 0)))
        for frame in result:
            cv2.putText(frame, title, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, .43,
                        (255, 255, 255), 1, cv2.LINE_AA)
        return result

    def save(path, iterator, size):
        if path.is_file():
            return
        temporary = path.with_name(f'.{path.stem}.partial.mp4')
        writer = imageio_ffmpeg.write_frames(str(temporary), size=size, fps=20,
            codec='libx264', quality=6, macro_block_size=1, ffmpeg_log_level='error',
            output_params=['-threads', '2'])
        try:
            writer.send(None)
            for frame in iterator:
                writer.send(np.ascontiguousarray(frame))
        finally:
            writer.close()
        temporary.replace(path)

    def render(environment):
        mu = environment['friction_mu']
        clips = []
        for index in environment['query_indices']:
            row = metadata[index]
            gt = np.concatenate([read_video_frames(DATASET / path, start_frame=65, num_frames=41)
                                 for path in row['video']], axis=2)
            pred = read_video_frames(predictions[index])
            if gt.shape != pred.shape or len(gt) != 41:
                raise ValueError(f'Shape mismatch for {index}: {gt.shape}, {pred.shape}')
            title = f'OOD mu={mu:.2f} action={row["action_id"]} A={row["push_amplitude"]:.2f}'
            clip = np.concatenate((labelled(gt, 'GT | ' + title), labelled(pred, 'Oracle: true mu')), axis=1)
            clips.append(clip)
            save(comparisons / f'ood_mu{mu:.2f}_sample{index:04d}_gt_oracle.mp4',
                 iter(clip), (clip.shape[2], clip.shape[1]))
        height, width = clips[0].shape[1:3]
        caption = np.zeros((height, width, 3), dtype=np.uint8)
        for line, text in enumerate((f'OOD friction mu={mu:.2f}', 'Nine source Event80 actions',
                                     'Top: GT / Bottom: Oracle', 'Both camera views retained',
                                     'All action outcomes are predictions', 'No test-time adaptation')):
            cv2.putText(caption, text, (16, 40 + 32 * line), cv2.FONT_HERSHEY_SIMPLEX,
                        .57, (255, 255, 255), 1, cv2.LINE_AA)
        def frames():
            for t in range(41):
                cells = [clip[t] for clip in clips] + [caption]
                yield np.concatenate((np.concatenate(cells[:5], axis=1),
                                      np.concatenate(cells[5:], axis=1)), axis=0)
        destination = grids / f'grid_ood_mu{mu:.2f}_all9_gt_oracle_2x5.mp4'
        save(destination, frames(), (5 * width, 2 * height))
        print(f'[grid] {destination}', flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(render, protocol['environments']))
    method = out / 'assessment/methods/oracle_mu_z32'
    videos = read_rows(method / 'video_object_per_environment.jsonl')
    decisions = read_rows(method / 'action_decisions.jsonl')
    summary = []
    for video in videos:
        subset = [row for row in decisions if row['environment_id'] == video['environment_id']]
        eligible = [row for row in subset if row.get('status') == 'ok'
                    and row.get('candidate_set_complete') and row.get('oracle_reachable')]
        summary.append(dict(friction_mu=video['friction_mu'], query_count=video['query_count'],
            centroid_ade_px=video['centroid_ade_px'], centroid_fde_px=video['centroid_fde_px'],
            psnr_multiview=video['psnr_multiview'], lpips_multiview=video['lpips_multiview'],
            target_count=len(subset), eligible_target_count=len(eligible),
            unreachable_target_count=sum(not row.get('oracle_reachable') for row in subset),
            target_success_count=sum(bool(row['task_success']) for row in eligible),
            strict_action_success_count=sum(bool(row['selected_is_oracle']) for row in eligible),
            target_success_rate=sum(bool(row['task_success']) for row in eligible) / len(eligible) if eligible else None,
            strict_action_success_rate=sum(bool(row['selected_is_oracle']) for row in eligible) / len(eligible) if eligible else None))
    summary.sort(key=lambda row: row['friction_mu'])
    (out / 'assessment/per_friction_summary.json').write_text(json.dumps(summary, indent=2))
    with (out / 'assessment/per_friction_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out / '.complete').write_text('36 predictions, formal metrics, comparisons, and four grids complete\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'finish'))
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    {'prepare': prepare, 'finish': finish}[args.phase](args.output_dir.resolve())
