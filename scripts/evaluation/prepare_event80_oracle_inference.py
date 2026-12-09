#!/usr/bin/env python3
"""Reuse the frozen Event80 ID5/OOD5 protocol for raw-mu Oracle inference."""
import argparse
import json
from pathlib import Path
import shutil

import yaml


ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'outputs/method_benchmarks/pushbox_friction_event80/oracle_mu_z32_train_job_159466'
PROTOCOL = ROOT / 'results/pushbox_friction_event80/event80_grid_id5_ood5_k1_oracle_informative_support25_60_v1/protocol/support_query_manifest.json'
METRICS = ROOT / 'configs/evaluation/event80/informative_support_complete_benchmark.yaml'
STEP = 6622


def prepare(out):
    checkpoint = TRAIN / 'checkpoints' / f'step-{STEP}.safetensors'
    table = checkpoint.with_suffix('.context_table.json')
    if not checkpoint.is_file() or not checkpoint.with_name(f'.{checkpoint.name}.complete').is_file():
        raise RuntimeError(f'Incomplete Oracle checkpoint: {checkpoint}')
    contexts = json.loads(table.read_text())
    protocol = json.loads(PROTOCOL.read_text())
    active = set(map(int, contexts['active_environment_ids']))
    for environment in protocol['environments']:
        trained = int(environment['mu_index']) in active
        if trained != (environment['domain'] == 'id'):
            raise RuntimeError(f'ID/OOD split does not match Oracle training: {environment}')
    config = yaml.safe_load((TRAIN / 'launch_config.yaml').read_text())
    metadata = (ROOT / config['dataset']['dataset_metadata_path']).resolve()
    rows = [json.loads(line) for line in metadata.read_text().splitlines() if line.strip()]
    selected = sorted({int(i) for e in protocol['environments'] for i in e['support_indices'] + e['query_indices']})
    for index in selected:
        row = rows[index]
        if int(row['episode_index']) != index or int(row['start_frame']) != 65 or int(row['end_frame']) != 105:
            raise ValueError(f'Incorrect sample/window at row {index}')
        if row.get('physical_context') != [row['friction_mu']]:
            raise ValueError(f'Oracle requires raw mu, not a Z-table entry: sample={index}')
    (out / 'protocol').mkdir(parents=True, exist_ok=True)
    (out / 'raw/predictions').mkdir(parents=True, exist_ok=True)
    shutil.copyfile(PROTOCOL, out / 'protocol/support_query_manifest.json')
    shutil.copyfile(table, out / f'protocol/step-{STEP}.context_table.json')
    config['dataset']['dataset_metadata_path'] = str(metadata)
    config['model']['model_paths'] = str(ROOT / 'models/Wan2.2-TI2V-5B')
    config['output'].update(ckpt_path=str(checkpoint), output_path=str(out / 'raw/predictions'), resume_from=None)
    (out / 'protocol/inference_config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out / 'protocol/indices.env').write_text('ALL_INDICES=' + ','.join(map(str, selected)) + '\n')
    evaluation = yaml.safe_load(METRICS.read_text())
    evaluation.update(benchmark_root=str(out), protocol_path=str(out / 'protocol/support_query_manifest.json'),
                      metadata_path=str(metadata), dataset_root=config['dataset']['dataset_base_path'],
                      output_root=str(out / 'assessment'), methods={'oracle_mu_z32': 'raw'})
    (out / 'protocol/evaluation_config.yaml').write_text(yaml.safe_dump(evaluation, sort_keys=False))
    provenance = dict(checkpoint=str(checkpoint), step=STEP, source_context_table=str(table),
                      source_training_config=str(TRAIN / 'launch_config.yaml'),
                      source_protocol=str(PROTOCOL), active_environment_ids=sorted(active),
                      inference=dict(condition='raw friction mu -> mu/0.25 -> MLP -> Z32 -> token and modulation',
                                     uses_true_friction=True, inner_loop=False, support_used_for_adaptation=False,
                                     seed=20260708, num_inference_steps=25, cfg_scale=1,
                                     frames=[65, 105], views=['main', 'wrist']),
                      query_count=90, support_diagnostic_count=10,
                      note='Support selection is oracle demonstration selection in the legacy protocol; '
                           'this method additionally receives the true physical coefficient. '
                           'No query future video is a generation input.')
    (out / 'provenance.json').write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2), flush=True)


def finish(out):
    import cv2
    import imageio_ffmpeg
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from wan_video_action.evaluation.io import read_video_frames

    cv2.setNumThreads(1)
    protocol = json.loads((out / 'protocol/support_query_manifest.json').read_text())
    config = yaml.safe_load((out / 'protocol/inference_config.yaml').read_text())
    dataset = Path(config['dataset']['dataset_base_path'])
    metadata = [json.loads(line) for line in Path(config['dataset']['dataset_metadata_path']).read_text().splitlines() if line.strip()]
    predictions = {}
    for path in (out / 'raw/predictions').glob('sample*.mp4'):
        index = int(path.name.split('_', 1)[0].removeprefix('sample'))
        if index in predictions:
            raise ValueError(f'Duplicate prediction for {index}')
        predictions[index] = path
    comparisons = out / 'comparisons'
    grids = out / 'grids'
    comparisons.mkdir(exist_ok=True)
    grids.mkdir(exist_ok=True)

    def labelled(video, label):
        result = np.pad(video, ((0, 0), (24, 0), (0, 0), (0, 0)))
        for frame in result:
            cv2.putText(frame, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1, cv2.LINE_AA)
        return result

    def write_video(path, frames, size):
        if path.is_file():
            return
        temporary = path.with_name(f'.{path.stem}.partial.mp4')
        writer = imageio_ffmpeg.write_frames(str(temporary), size=size, fps=20,
            codec='libx264', quality=6, macro_block_size=1, ffmpeg_log_level='error',
            output_params=['-threads', '2'])
        try:
            writer.send(None)
            for frame in frames:
                writer.send(np.ascontiguousarray(frame))
        finally:
            writer.close()
        temporary.replace(path)

    def render(environment):
        support = int(environment['support_indices'][0])
        indices = [support] + list(map(int, environment['query_indices']))
        domain, mu = environment['domain'], float(environment['friction_mu'])
        clips = []
        for index in indices:
            row = metadata[index]
            gt_views = [read_video_frames(dataset / path, start_frame=65, num_frames=41) for path in row['video']]
            gt = np.concatenate(gt_views, axis=2)
            prediction = read_video_frames(predictions[index])
            if gt.shape != prediction.shape or len(gt) != 41:
                raise ValueError(f'Unexpected GT/prediction shapes at {index}: {gt.shape}, {prediction.shape}')
            suffix = ' reference support' if index == support else ' query'
            text = f'{domain.upper()} mu={mu:.5f} a={row["action_id"]}{suffix}'
            clip = np.concatenate((labelled(gt, 'GT | ' + text), labelled(prediction, 'Oracle: true mu')), axis=1)
            if index == support:
                for frame in clip:
                    cv2.rectangle(frame, (1, 1), (frame.shape[1] - 2, frame.shape[0] - 2), (255, 220, 0), 3)
            clips.append(clip)
            write_video(comparisons / f'{domain}_sample{index:04d}_episode{index:06d}_gt_oracle.mp4',
                        iter(clip), (clip.shape[2], clip.shape[1]))
        height, width = clips[0].shape[1:3]
        def grid_frames():
            for frame in range(41):
                yield np.concatenate([np.concatenate([clip[frame] for clip in clips[:5]], axis=1),
                                      np.concatenate([clip[frame] for clip in clips[5:]], axis=1)], axis=0)
        destination = grids / f'grid_{domain}_mu{mu:.6f}_support{support:04d}_plus9queries_gt_oracle_2x5.mp4'
        write_video(destination, grid_frames(), (width * 5, height * 2))
        print(f'[grid] {destination}', flush=True)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(render, protocol['environments']))

    table = json.loads((out / f'protocol/step-{STEP}.context_table.json').read_text())
    records = table['records']
    z = np.asarray([np.asarray(row['context']).reshape(-1) for row in records], dtype=float)
    mu = np.asarray([row['friction_mu'] for row in records], dtype=float)
    active = np.asarray(table['active_environment_ids'], dtype=int)
    mean = z[active].mean(axis=0)
    _, singular, components = np.linalg.svd(z[active] - mean, full_matrices=False)
    xy = (z - mean) @ components[:2].T
    variance = singular ** 2 / max(float(np.sum(singular ** 2)), 1e-15)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    norm, cmap = Normalize(float(mu.min()), float(mu.max())), plt.get_cmap('coolwarm')
    ax.scatter(xy[active, 0], xy[active, 1], c=mu[active], cmap=cmap, norm=norm,
               marker='o', s=50, edgecolor='white', linewidth=.5, label='training time Z (active 35)')
    for domain in ('id', 'ood'):
        selected = np.asarray([e['mu_index'] for e in protocol['environments'] if e['domain'] == domain], dtype=int)
        ax.scatter(xy[selected, 0], xy[selected, 1], marker='^', s=85,
                   facecolors=cmap(norm(mu[selected])) if domain == 'ood' else 'none',
                   edgecolors='black', linewidth=1, label=f'inference time Oracle Z ({domain.upper()})')
    ax.set(xlabel=f'PC1 ({variance[0]:.1%})', ylabel=f'PC2 ({variance[1]:.1%})', title=f'Oracle raw-mu to Z32, step {STEP}')
    ax.legend(loc='best', fontsize=8)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, label='Friction mu (blue: low; red: high)')
    fig.savefig(out / 'oracle_training_inference_z_pca.svg')
    fig.savefig(out / 'oracle_training_inference_z_pca.png', dpi=180)
    plt.close(fig)
    (out / '.complete').write_text('inference, frozen-protocol metrics, comparisons, grids, and Oracle Z PCA complete\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'finish'))
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    {'prepare': prepare, 'finish': finish}[args.phase](args.output_dir.resolve())
