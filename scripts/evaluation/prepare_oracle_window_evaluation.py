#!/usr/bin/env python3
"""Repeat an existing Oracle protocol with a shifted, equal-length video window."""
import argparse
import csv
import json
from pathlib import Path
import re

import yaml


ROOT = Path(__file__).resolve().parents[2]


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(source, out, start):
    if source == out:
        raise ValueError('A shifted-window evaluation must use a new output directory')
    config = yaml.safe_load((source / 'protocol/inference_config.yaml').read_text())
    evaluation = yaml.safe_load((source / 'protocol/evaluation_config.yaml').read_text())
    protocol = json.loads((source / 'protocol/support_query_manifest.json').read_text())
    length = int(config['video']['num_frames'])
    end = start + length - 1
    if start < 0 or length % 4 != 1:
        raise ValueError('Expected a nonnegative start and a 4n+1 frame window')
    if not config['physical_context'].get('physical_context_oracle_friction'):
        raise ValueError('This entrypoint is restricted to raw-friction Oracle checkpoints')
    metadata = rows(resolve(config['dataset']['dataset_metadata_path']))
    previous_starts = sorted({int(row['start_frame']) for row in metadata})
    for row in metadata:
        if row.get('physical_context') != [row['friction_mu']]:
            raise ValueError('Oracle metadata must contain physical_context=[raw_mu]')
        row.update(start_frame=start, end_frame=end, length=length, valid_frames=length, pad_short=False)
        row['sample_id'] = re.sub(r'frames\d{4}-\d{4}', f'frames{start:04d}-{end:04d}', row['sample_id'])
        row['chunk_type'] = f'push_{start}_{end}'
    selected = sorted({int(i) for environment in protocol['environments']
                       for i in environment['support_indices'] + environment['query_indices']})
    protocol['evaluation_id'] += f'_frames{start}_{end}'
    protocol['window'] = dict(start_frame=start, end_frame=end, num_frames=length)
    (out / 'protocol').mkdir(parents=True, exist_ok=True)
    (out / 'raw/predictions').mkdir(parents=True, exist_ok=True)
    metadata_path = out / 'protocol/evaluation_metadata.jsonl'
    metadata_path.write_text(''.join(json.dumps(row) + '\n' for row in metadata))
    (out / 'protocol/support_query_manifest.json').write_text(json.dumps(protocol, indent=2))
    (out / 'protocol/indices.env').write_text('ALL_INDICES=' + ','.join(map(str, selected)) + '\n')
    config['dataset']['dataset_metadata_path'] = str(metadata_path)
    config['output']['output_path'] = str(out / 'raw/predictions')
    (out / 'protocol/inference_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    evaluation.update(benchmark_root=str(out), protocol_path=str(out / 'protocol/support_query_manifest.json'),
                      metadata_path=str(metadata_path), output_root=str(out / 'assessment'),
                      methods={'oracle_mu_z32': 'raw'})
    (out / 'protocol/evaluation_config.yaml').write_text(yaml.safe_dump(evaluation, sort_keys=False))
    provenance = dict(source_run=str(source), checkpoint=config['output']['ckpt_path'],
                      dataset=config['dataset']['dataset_base_path'], previous_start_frames=previous_starts,
                      start_frame=start, end_frame=end, num_frames=length, oracle_only=True,
                      oracle_raw_mu=True, inner_loop=False, source_results_modified=False,
                      selected_samples=len(selected), query_count=sum(len(e['query_indices']) for e in protocol['environments']),
                      use_model_predictions_for_support=bool(evaluation.get('use_model_predictions_for_support', False)),
                      action_target_config=evaluation['action_target_config'], target_regions_changed=False,
                      num_inference_steps=25, cfg_scale=1, seed=20260708)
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
    config = yaml.safe_load((out / 'protocol/inference_config.yaml').read_text())
    dataset = resolve(config['dataset']['dataset_base_path'])
    metadata = rows(out / 'protocol/evaluation_metadata.jsonl')
    predictions = {}
    for path in (out / 'raw/predictions').glob('sample*.mp4'):
        index = int(path.name.split('_', 1)[0].removeprefix('sample'))
        if index in predictions:
            raise ValueError(f'Duplicate prediction for {index}')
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
        indices = list(dict.fromkeys(environment['support_indices'] + environment['query_indices']))
        clips = []
        for index in indices:
            row = metadata[index]
            gt = np.concatenate([read_video_frames(dataset / path, start_frame=row['start_frame'], num_frames=row['length'])
                                 for path in row['video']], axis=2)
            prediction = read_video_frames(predictions[index])
            if gt.shape != prediction.shape or len(gt) != row['length']:
                raise ValueError(f'Unexpected prediction shape at {index}: {gt.shape}, {prediction.shape}')
            title = f'{environment["domain"].upper()} mu={row["friction_mu"]:.5f} a={row["action_id"]} frames{row["start_frame"]}-{row["end_frame"]}'
            clip = np.concatenate((labelled(gt, 'GT | ' + title), labelled(prediction, 'Oracle: true mu')), axis=1)
            clips.append(clip)
            save(comparisons / f'{environment["domain"]}_sample{index:04d}_gt_oracle.mp4',
                 iter(clip), (clip.shape[2], clip.shape[1]))
        if len(clips) > 10:
            raise ValueError('Compact grids support at most ten cases per environment')
        height, width = clips[0].shape[1:3]
        blank = np.zeros((height, width, 3), dtype=np.uint8)
        cv2.putText(blank, f'Oracle mu={environment["friction_mu"]:.5f}', (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1, cv2.LINE_AA)
        def frames():
            for t in range(len(clips[0])):
                cells = [clip[t] for clip in clips] + [blank] * (10 - len(clips))
                yield np.concatenate((np.concatenate(cells[:5], axis=1), np.concatenate(cells[5:], axis=1)), axis=0)
        destination = grids / f'grid_{environment["domain"]}_mu{environment["friction_mu"]:.6f}_gt_oracle_2x5.mp4'
        save(destination, frames(), (5 * width, 2 * height))
        print(f'[grid] {destination}', flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(render, protocol['environments']))
    method = out / 'assessment/methods/oracle_mu_z32'
    decisions = rows(method / 'action_decisions.jsonl')
    summary = []
    for video in rows(method / 'video_object_per_environment.jsonl'):
        subset = [row for row in decisions if row['environment_id'] == video['environment_id']]
        eligible = [row for row in subset if row.get('status') == 'ok' and row.get('candidate_set_complete') and row.get('oracle_reachable')]
        summary.append(dict(video,
            target_count=len(subset), eligible_target_count=len(eligible),
            unreachable_target_count=sum(not row.get('oracle_reachable') for row in subset),
            target_success_count=sum(bool(row['task_success']) for row in eligible),
            strict_action_success_count=sum(bool(row['selected_is_oracle']) for row in eligible)))
    (out / 'assessment/per_environment_summary.json').write_text(json.dumps(summary, indent=2))
    with (out / 'assessment/per_environment_summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    evaluation_protocol_path = out / 'assessment/protocol.json'
    evaluation_protocol = json.loads(evaluation_protocol_path.read_text())
    window = protocol['window']
    evaluation_protocol['ground_truth_window'] = f'metadata start_frame and length ({window["start_frame"]}-{window["end_frame"]} for this run)'
    evaluation_protocol_path.write_text(json.dumps(evaluation_protocol, indent=2))
    (out / '.complete').write_text('Oracle shifted-window inference, metrics, comparisons, and grids complete\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'finish'))
    parser.add_argument('--source-run', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--start-frame', type=int, default=60)
    args = parser.parse_args()
    if args.phase == 'prepare':
        if args.source_run is None:
            parser.error('--source-run is required for prepare')
        prepare(args.source_run.resolve(), args.output_dir.resolve(), args.start_frame)
    else:
        finish(args.output_dir.resolve())
