#!/usr/bin/env python3
"""Matched flat-control audit in pixels, commands, states, and frozen Wan VAE space."""
import argparse
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw


OLD = Path('/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox/libero_push_box_event_tap_segmented80_10action_hidden_lerobot_A500_offset160_stop_2026-07-05_hai-machine/hidden_straight_lerobot')
NEW = Path('/afs/ir/users/c/y/cyzhou05/TTT-Physics/datasets/pushbox_tilt/libero_push_box_gravity_equivalent_15env_10action_noleak_lerobot_2026-11-06_hai-machine')
VIEWS = ('observation.images.image', 'observation.images.wrist_image')


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def frames(root, episode, view):
    path = root / 'videos' / f'chunk-{episode // 1000:03d}' / view / f'episode_{episode:06d}.mp4'
    result = {}
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f'Unable to open video: {path}')
        for index in range(66):
            valid, frame = capture.read()
            if not valid:
                break
            if index in (0, 65):
                result[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    if set(result) != {0, 65}:
        raise RuntimeError(f'Missing conditioning frame: {path}')
    return result


def arrays(root, episode):
    path = root / 'data' / f'chunk-{episode // 1000:03d}' / f'episode_{episode:06d}.parquet'
    data = pd.read_parquet(path, columns=['action', 'observation.state'])
    return {key: np.stack(data[key].to_numpy()).astype(np.float64) for key in data}


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    d = a - b
    rmse = float(np.sqrt(np.mean(d * d)))
    return dict(rmse=rmse, relative_rmse=rmse / max(float(np.sqrt(np.mean(a * a))), 1e-12),
                cosine=float(np.vdot(a.ravel(), b.ravel()) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)))


def heatmap(values, size):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import colormaps
    scale = max(float(np.quantile(values, .99)), 1e-8)
    rgb = (colormaps['magma'](np.clip(values / scale, 0, 1))[..., :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb).resize(size, Image.Resampling.NEAREST)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--vae-path', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    old_rows = jsonl(OLD / 'meta/push_box_episode_metadata.jsonl')
    new_rows = jsonl(NEW / 'meta/push_box_episode_metadata.jsonl')
    flat = [row for row in new_rows if abs(float(row['theta_deg'])) < 1e-10]
    pairs, action_rows, pixel_rows, frame_cache = [], [], [], {}
    for row in flat:
        candidates = [old for old in old_rows if old['action_id'] == row['action_id']]
        old = min(candidates, key=lambda item: abs(item['mu'] - row['base_friction_mu']))
        oi, ni = old['episode_index'], row['episode_index']
        prefix = dict(old_episode=oi, new_episode=ni, action_id=row['action_id'],
                      A=row['A'], old_mu=old['mu'], new_mu=row['base_friction_mu'])
        pairs.append(dict(prefix, old_contact=old['metrics'].get('contact_frame'),
                          old_stop=old['metrics'].get('forced_stop_frame'),
                          new_contacts=row['metrics'].get('robot_contact_frames'),
                          new_release=row['release_frame']))
        oa, na = arrays(OLD, oi), arrays(NEW, ni)
        oa, na = {k: v[:106] for k, v in oa.items()}, {k: v[:106] for k, v in na.items()}
        delta = na['action'] - oa['action']
        detail = dict(prefix, old_contact=old['metrics'].get('contact_frame'),
                      old_stop=old['metrics'].get('forced_stop_frame'), new_release=row['release_frame'],
                      changed_action_frames_65_105=int(np.any(abs(delta[65:106]) > 1e-6, axis=1).sum()),
                      max_action_abs_difference_65_105=float(abs(delta[65:106]).max()),
                      old_positive_x_command_sum_70_105=float(oa['action'][70:106, 0].clip(0).sum()),
                      new_positive_x_command_sum_70_105=float(na['action'][70:106, 0].clip(0).sum()))
        for frame in (0, 65, 70, 75, 85, 105):
            detail[f'eef_xyz_distance_m_frame{frame}'] = float(np.linalg.norm(
                na['observation.state'][frame, :3] - oa['observation.state'][frame, :3]))
        action_rows.append(detail)
        for view in VIEWS:
            old_frames, new_frames = frames(OLD, oi, view), frames(NEW, ni, view)
            for frame in (0, 65):
                a, b = old_frames[frame], new_frames[frame]
                frame_cache[(ni, view, frame)] = (a, b)
                mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
                pixel_rows.append(dict(prefix, view=view, frame=frame,
                                       mae_255=float(np.mean(abs(a.astype(float) - b.astype(float)))),
                                       psnr_db=float(10 * np.log10(255 ** 2 / max(mse, 1e-12)))))
    write_csv(out / 'matched_action_state.csv', action_rows)
    write_csv(out / 'matched_pixels.csv', pixel_rows)
    (out / 'matched_pairs.json').write_text(json.dumps(pairs, indent=2))
    print(f'CPU audit complete: {len(pairs)} matched pairs', flush=True)

    import torch
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.wan_video import WanVideoPipeline
    from wan_video_action.models.wan_video_vae import apply_wan_vae_compat

    torch.set_num_threads(1)
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device='cuda', tokenizer_config=None,
        model_configs=[ModelConfig(path=str(args.vae_path))])
    if pipe.vae is None:
        raise RuntimeError('Wan VAE was not loaded')
    apply_wan_vae_compat(pipe.vae)
    pipe.vae.eval().requires_grad_(False)
    feature_rows, encoded = [], {}
    for pair_index, pair in enumerate(pairs):
        ni = pair['new_episode']
        for view in VIEWS:
            for frame in (0, 65):
                a, b = frame_cache[(ni, view, frame)]
                tensor = torch.from_numpy(np.stack((a, b)).copy()).permute(0, 3, 1, 2).unsqueeze(2)
                tensor = (tensor.to(device='cuda', dtype=torch.bfloat16) / 127.5) - 1
                with torch.inference_mode():
                    z = pipe.vae.encode(tensor, device='cuda', tiled=False).float().cpu().numpy()
                encoded[(ni, view, frame)] = z
                feature_rows.append(dict(old_episode=pair['old_episode'], new_episode=ni,
                                         old_mu=pair['old_mu'], new_mu=pair['new_mu'],
                                         action_id=pair['action_id'], view=view, frame=frame,
                                         latent_shape=str(list(z[0].shape)), **compare(z[0], z[1])))
        print(f'VAE matched pair {pair_index + 1}/{len(pairs)}', flush=True)
    write_csv(out / 'matched_vae_features.csv', feature_rows)
    np.savez_compressed(out / 'matched_vae_latents.npz', **{
        f'new{key[0]:06d}_{key[1].rsplit(".", 1)[-1]}_frame{key[2]:03d}': value
        for key, value in encoded.items()})

    summary = dict(job_id=os.environ.get('SLURM_JOB_ID'), model=str(args.vae_path),
                   comparison='Frozen Wan2.2 VAE, deterministic encoder mean, independent single-frame inputs',
                   pairs=len(pairs), note='mu=0.02 pairs use old mu=0.0196; mu=0.06 and 0.15 are exact controls',
                   feature_groups=[], action6_controls=[row for row in action_rows if row['action_id'] == 6])
    for view in VIEWS:
        for frame in (0, 65):
            selected = [row for row in feature_rows if row['view'] == view and row['frame'] == frame]
            summary['feature_groups'].append(dict(view=view, frame=frame,
                mean_cosine=float(np.mean([r['cosine'] for r in selected])),
                mean_rmse=float(np.mean([r['rmse'] for r in selected])),
                mean_relative_rmse=float(np.mean([r['relative_rmse'] for r in selected]))))
    # A natural within-source action variation baseline, not a calibrated OOD detector.
    summary['action_variation_baseline'] = []
    for mu in (.02, .06, .15):
        these = [p for p in pairs if abs(p['new_mu'] - mu) < 1e-9]
        for view in VIEWS:
            zs = [encoded[(p['new_episode'], view, 65)] for p in these]
            within = [float(np.sqrt(np.mean((zs[i][0] - zs[j][0]) ** 2)))
                      for i in range(len(zs)) for j in range(i)]
            matched = [float(np.sqrt(np.mean((z[0] - z[1]) ** 2))) for z in zs]
            summary['action_variation_baseline'].append(dict(mu=mu, view=view,
                old_different_actions_mean_rmse=float(np.mean(within)),
                same_action_old_new_mean_rmse=float(np.mean(matched))))
    (out / 'vae_feature_summary.json').write_text(json.dumps(summary, indent=2))

    target = next(p for p in pairs if p['action_id'] == 6 and abs(p['new_mu'] - .06) < 1e-9)
    for frame in (0, 65):
        canvas = Image.new('RGB', (4 * 224, 2 * 250 + 30), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((5, 5), f'Flat mu=.06 A=.32 frame={frame}; heatmaps independently normalized', fill='black')
        for vi, view in enumerate(VIEWS):
            a, b = frame_cache[(target['new_episode'], view, frame)]
            z = encoded[(target['new_episode'], view, frame)]
            pixel_d = np.sqrt(np.mean((a.astype(float) - b.astype(float)) ** 2, axis=-1))
            feature_d = np.sqrt(np.mean((z[0] - z[1]) ** 2, axis=0)).squeeze(0)
            panels = [Image.fromarray(a), Image.fromarray(b), heatmap(pixel_d, (224, 224)),
                      heatmap(feature_d, (224, 224))]
            for column, (title, panel) in enumerate(zip(('OLD', 'NEW', 'Pixel difference', 'Wan VAE feature difference'), panels)):
                y = 30 + vi * 250
                draw.text((column * 224 + 4, y), title, fill='black')
                canvas.paste(panel, (column * 224, y + 20))
        canvas.save(out / f'flat_mu006_A032_frame{frame:03d}_pixel_vae_features.png')
    (out / '.vae_features_complete').write_text('complete\n')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
