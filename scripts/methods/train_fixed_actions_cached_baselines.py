#!/usr/bin/env python3
"""Single-view immutable caches around the existing native Event80 baselines."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]


def atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2) + '\n')


def prepare(recipe_path, method, out):
    recipe_bytes = recipe_path.read_bytes()
    recipe = yaml.safe_load(recipe_bytes)
    source_path = ROOT / recipe['source_configs'][method]
    source_bytes = source_path.read_bytes()
    max_updates = int(recipe['max_updates'])
    protected_steps = [int(step) for step in recipe.get('protected_checkpoint_steps', [max_updates])]
    identity = dict(method=method, recipe_sha256=hashlib.sha256(recipe_bytes).hexdigest(),
                    source_config_sha256=hashlib.sha256(source_bytes).hexdigest(), max_updates=max_updates)
    if max_updates < 1 or recipe['window'] != [65,105]:
        raise ValueError('These baselines require a positive update limit and the fixed window')
    if any(not 1 <= step <= max_updates for step in protected_steps):
        raise ValueError('Protected checkpoint steps must be within the run length')
    if method == 'standard' and any(step != max_updates for step in protected_steps):
        raise ValueError('Only the DINO baseline supports mid-run protection in this entrypoint')
    marker = out / 'prepared.json'
    if marker.is_file():
        if json.loads(marker.read_text()) != identity:
            raise ValueError('Refuse to change an already prepared baseline output directory')
        print('[prepared_reuse] ' + str(out), flush=True)
        return
    config = yaml.safe_load(source_bytes)
    source_rows = [json.loads(line) for line in (ROOT / recipe['source_metadata']).read_text().splitlines() if line.strip()]
    active = set(recipe['active_environment_ids'])
    selected = []
    for source in source_rows:
        if int(source['mu_index']) not in active:
            continue
        row = copy.deepcopy(source)
        if (int(row['start_frame']), int(row['end_frame'])) != (65,105):
            raise ValueError('The source episode metadata is not the fixed benchmark window')
        row.update(dataset_split='train', environment_index=int(row['mu_index']),
                   sampling_kind='precise')
        selected.append(row)
    if len(selected) != 350 or len(active) != 35:
        raise ValueError('Expected exactly 35 training environments and ten actions each')
    data = out / 'data'
    data.mkdir(parents=True, exist_ok=True)
    atomic_text(data / 'train.jsonl', ''.join(json.dumps(row) + '\n' for row in selected))
    shutil.copyfile(ROOT / recipe['source_action_stats'], data / 'action_stats.json')
    atomic_text(data / 'active35.yaml', yaml.safe_dump(dict(selection=dict(active_environment_ids=recipe['active_environment_ids'])), sort_keys=False))
    config['dataset'].update(dataset_base_path=recipe['dataset_root'],
        dataset_metadata_path=str(data / 'train.jsonl'), dataset_num_workers=0, dataset_repeat=1)
    config['video'].update(num_frames=41, frame_stride=1, num_history_frames=1,
        pad_short_chunks=False, video_light_augmentation_enabled=False)
    config['action']['action_stat_path'] = str(data / 'action_stats.json')
    config['training'].update(seed=recipe['seed'], stage1_warmup_steps=recipe['warmup_steps'])
    config['output'].update(output_path=str(out / 'checkpoints'),
        ckpt_path=str(ROOT / recipe['source_checkpoint']), resume_from=None,
        save_steps=recipe['save_steps'], checkpoint_keep_last=recipe['checkpoint_keep_last'],
        checkpoint_save_minutes=30, log_steps=recipe['log_steps'])
    if method == 'standard':
        config['standard_pooled'] = dict(standard_max_updates=max_updates,
            standard_environments_per_rank=recipe['standard_environments_per_rank'],
            standard_episodes_per_environment=recipe['standard_episodes_per_environment'])
    else:
        config['dinov2_amortized_context'].update(
            dinov2_active_environment_manifest=str(data / 'active35.yaml'),
            dinov2_environment_key='mu_index', dinov2_action_key='action_id',
            dinov2_support_k=recipe['dinov2_support_k'],
            dinov2_environments_per_rank=recipe['dinov2_environments_per_rank'],
            dinov2_queries_per_environment=recipe['dinov2_queries_per_environment'],
            dinov2_distinct_actions=recipe.get('dinov2_distinct_actions', False),
            dinov2_tensor_batch_size=recipe.get('dinov2_tensor_batch_size', 1),
            dinov2_max_updates=max_updates)
    atomic_text(out / 'config.yaml', yaml.safe_dump(config, sort_keys=False))
    save_json(out / 'run_plan.json', dict(identity, dataset=recipe['dataset_root'],
        active_environment_ids=recipe['active_environment_ids'], training_clips=350,
        window=[65,105], camera_views=1, curriculum=False, test_time_training=False,
        physical_context=(method == 'dino'), oracle_physics_input=False,
        initialization='original BLM', frozen_vae_cache=True, frozen_dino_cache=(method == 'dino'),
        world_size=2, node_frame_cache=recipe.get('node_frame_cache', False),
        standard_batch_per_rank=(recipe['standard_environments_per_rank'] *
            recipe['standard_episodes_per_environment']) if method == 'standard' else None,
        dino_query_batch_per_rank=(recipe['dinov2_environments_per_rank'] *
            recipe['dinov2_queries_per_environment']) if method == 'dino' else None,
        dino_tensor_batch_size=recipe.get('dinov2_tensor_batch_size', 1) if method == 'dino' else None,
        protected_checkpoint_steps=protected_steps,
        final_checkpoint_step=max_updates, ordinary_checkpoint_keep_last=recipe['checkpoint_keep_last']))
    save_json(marker, identity)
    print(json.dumps(dict(method=method, output=str(out), training_clips=350,
                         active_environments=35, max_updates=max_updates, window=[65,105])), flush=True)


def stage_frames(out, cache):
    from wan_video_action.evaluation.io import read_video_frames
    config = yaml.safe_load((out / 'config.yaml').read_text())
    base = Path(config['dataset']['dataset_base_path'])
    rows = [json.loads(line) for line in (out / 'data/train.jsonl').read_text().splitlines() if line.strip()]
    if len(rows) != 350:
        raise ValueError('The node frame cache requires the exact active-35 training subset')
    frames = np.lib.format.open_memmap(cache / 'frames.npy', mode='w+', dtype=np.uint8,
                                      shape=(len(rows),41,224,224,3))
    index = {}
    for i,row in enumerate(rows):
        if len(row['video']) != 1 or (row['start_frame'],row['end_frame']) != (65,105):
            raise ValueError('The node frame cache only accepts the fixed single-view window')
        path = (base / row['video'][0]).resolve()
        if str(path) in index:
            raise ValueError(f'Duplicate episode in node frame cache: {path}')
        clip = read_video_frames(path,65,41)
        if clip.shape != (41,224,224,3) or clip.dtype != np.uint8:
            raise ValueError(f'Unexpected decoded video at {path}: {clip.shape}, {clip.dtype}')
        frames[i] = clip
        index[str(path)] = i
        if (i + 1) % 50 == 0:
            print(f'[node_frame_cache] decoded {i + 1}/{len(rows)}', flush=True)
    frames.flush()
    save_json(cache / 'index.json',index)


def train(method, out, runtime, frame_cache=None):
    import torch
    import wan_video_action.data as data_module
    from wan_video_action.evaluation.io import read_video_frames
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Training requires a GPU compute allocation')
    if int(os.environ.get('WORLD_SIZE', '1')) != 2:
        raise RuntimeError('Both baselines require exactly two GPU ranks')
    gpu_models = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    if len(gpu_models) != 2 or len(set(gpu_models)) != 1 or not any(kind in gpu_models[0] for kind in ('H200','B200')):
        raise RuntimeError(f'Expected two identical H200 or B200 GPUs, got {gpu_models}')
    print('[baseline_gpu_models] ' + json.dumps(gpu_models),flush=True)
    if any((out / 'checkpoints').glob('step-*.safetensors')):
        raise RuntimeError('Existing trained weights detected: refuse to restart from BLM in this directory')
    plan = json.loads((out / 'run_plan.json').read_text())
    if bool(plan.get('node_frame_cache')) != (frame_cache is not None):
        raise ValueError('Runtime node frame cache does not match the prepared recipe')
    frame_index = json.loads((frame_cache / 'index.json').read_text()) if frame_cache else None
    cached_frames = np.load(frame_cache / 'frames.npy',mmap_mode='r') if frame_cache else None

    def video_factory(**settings):
        if (int(settings['num_frames']),int(settings['height']),int(settings['width'])) != (41,224,224):
            raise ValueError('Expected one-camera 41x224x224 clips')
        def operator(payload):
            views = list(payload) if isinstance(payload,(list,tuple)) else [payload]
            if len(views) == 1 and isinstance(views[0],dict) and isinstance(views[0].get('data'),(list,tuple)):
                views = [dict(views[0],data=path) for path in views[0]['data']]
            if len(views) != 1 or not isinstance(views[0],dict):
                raise ValueError('Expected exactly one frame-range main-camera view')
            view = views[0]
            if (int(view['start_frame']),int(view['end_frame'])) != (65,105):
                raise ValueError('Do not change the baseline training window')
            path = Path(view['data'])
            if not path.is_absolute():
                path = Path(settings['base_path']) / path
            frames = (cached_frames[frame_index[str(path.resolve())]] if cached_frames is not None
                      else read_video_frames(path,65,41))
            if frames.shape != (41,224,224,3):
                raise ValueError(f'Unexpected video geometry: {frames.shape}')
            return torch.from_numpy(np.array(frames,copy=True)).permute(3,0,1,2).unsqueeze(0).float().mul_(2/255).sub_(1).contiguous()
        return operator
    data_module.create_video_operator = video_factory
    if method == 'standard':
        from scripts.methods import train_real97_standard_pooled as entry
    else:
        from scripts.methods import train_dinov2_event80 as entry
    original_build = entry.build_dataset

    class CachedDataset:
        def __init__(self, dataset):
            self.dataset = dataset
            self.cache = {}
        def __len__(self):
            return len(self.dataset)
        def __getattr__(self, name):
            return getattr(self.dataset,name)
        def __getitem__(self, index):
            index = int(index)
            if index not in self.cache:
                self.cache[index] = self.dataset[index]
            item = dict(self.cache[index])
            item['video'] = item['video'].clone()
            item['video']._baseline_cache_index = index
            if isinstance(item['action'],torch.Tensor):
                item['action'] = item['action'].clone()
            else:
                item['action'] = np.array(item['action'],copy=True)
            item['_baseline_cache_index'] = index
            return item
    entry.build_dataset = lambda *args,**kwargs: CachedDataset(original_build(*args,**kwargs))
    original_wan = entry.WanTrainingModule

    class CachedWan(original_wan):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if any(parameter.requires_grad for parameter in self.pipe.vae.parameters()):
                raise ValueError('Frozen-VAE caching requires an actually frozen VAE')
            self._immutable_vae_cache = {}
            self._baseline_current_index = None
            original_encode = self.pipe.vae.encode
            def encode(video,*positional,**keyword):
                if self._baseline_current_index is None:
                    return original_encode(video,*positional,**keyword)
                value = video[0] if isinstance(video,(list,tuple)) else video
                frames = int(value.shape[-3])
                if frames not in (1,41):
                    raise ValueError(f'Unexpected frozen-VAE input length: {frames}')
                key = (self._baseline_current_index,frames)
                if key not in self._immutable_vae_cache:
                    latent = original_encode(video,*positional,**keyword)
                    self._immutable_vae_cache[key] = latent.detach().cpu().contiguous().pin_memory()
                    return latent
                return self._immutable_vae_cache[key].to(device=self.pipe.device,non_blocking=True).clone()
            self.pipe.vae.encode = encode
            print('[baseline_cache] immutable frozen VAE cache enabled; all trainable encodings remain fresh',flush=True)
        def forward(self,data,*args,**kwargs):
            self._baseline_current_index = int(data['_baseline_cache_index'])
            self.pipe.vae.eval()
            try:
                return super().forward(data,*args,**kwargs)
            finally:
                self._baseline_current_index = None
        def _prepare_pipeline_inputs(self, data):
            self._baseline_current_index = int(data['_baseline_cache_index'])
            self.pipe.vae.eval()
            try:
                inputs = self.transfer_data_to_device(
                    self.get_pipeline_inputs(data),self.pipe.device,self.pipe.torch_dtype
                )
                inputs = self.apply_video_light_augmentation(inputs)
                for unit in self.pipe.units:
                    inputs = self.pipe.unit_runner(unit,self.pipe,*inputs)
                return inputs
            finally:
                self._baseline_current_index = None
    entry.WanTrainingModule = CachedWan
    if method == 'dino':
        original_visual = entry.DINOv2WanTrainingModule.extract_support_visual
        def extract(self, video):
            if self.support_light_augmentation_enabled:
                raise ValueError('Immutable DINO feature cache is incompatible with stochastic support augmentation')
            index = int(video._baseline_cache_index)
            if not hasattr(self,'_immutable_dino_cache'):
                self._immutable_dino_cache = {}
            if index not in self._immutable_dino_cache:
                features,indices,count = original_visual(self,video)
                self._immutable_dino_cache[index] = (features.detach().cpu(),indices,count)
            features,indices,count = self._immutable_dino_cache[index]
            device = next(self.support_encoder.dino.parameters()).device
            return features.to(device=device).clone(),indices,count
        entry.DINOv2WanTrainingModule.extract_support_visual = extract
        original_logger = entry.TimedRetentionModelLogger
        protected_steps = set(plan.get('protected_checkpoint_steps', [7300]))
        class ProtectedCheckpointLogger(original_logger):
            def on_step_end(self, accelerator, model, save_steps=None, **kwargs):
                step = self.num_steps + 1
                protect = step in protected_steps
                super().on_step_end(accelerator,model,1 if protect else save_steps,**kwargs)
                if protect:
                    if accelerator.is_main_process:
                        pin_checkpoint(method,out,step)
                    accelerator.wait_for_everyone()
        entry.TimedRetentionModelLogger = ProtectedCheckpointLogger
    else:
        original_save = entry.save_checkpoint
        def checkpoint(accelerator,model,args,step,*,protected=False,reason='periodic'):
            # step2300 is specific to the old real97 experiment, not this run.
            if step == 2300 and reason == 'step2300':
                protected = False
            return original_save(accelerator,model,args,step,protected=protected,reason=reason)
        entry.save_checkpoint = checkpoint
    sys.argv = [str(entry.__file__),'--config',str(runtime)]
    entry.main()


def checkpoint_record(method, out, step):
    candidates = [out/f'checkpoints/step-{step}.safetensors',out/f'checkpoints/protected/step-{step}.safetensors',
                  out/f'protected_checkpoints/step-{step}/step-{step}.safetensors']
    source = next((path for path in candidates if path.is_file()),None)
    if source is None:
        raise RuntimeError(f'Training did not reach a saved step {step}')
    with source.open('rb') as handle:
        size = struct.unpack('<Q',handle.read(8))[0]
        header = json.loads(handle.read(size))
    expected = 8 + size + max(value['data_offsets'][1] for key,value in header.items() if key != '__metadata__')
    if source.stat().st_size != expected:
        raise RuntimeError('Final model file is incomplete; refuse to protect it')
    return dict(method=method,step=step,checkpoint=str(source),bytes=expected,timestamp=time.time())


def pin_checkpoint(method, out, step):
    record = checkpoint_record(method,out,step)
    source = Path(record['checkpoint'])
    protected = out/f'protected_checkpoints/step-{step}'
    protected.mkdir(parents=True,exist_ok=True)
    destination = protected/source.name
    if not destination.exists():
        os.link(source,destination)
    shutil.copyfile(out/'config.yaml',protected/'training_config.yaml')
    record['checkpoint'] = str(destination)
    save_json(protected/'.complete',record)
    print('[baseline_protected] '+json.dumps(record),flush=True)
    return record


def finalize(method, out):
    plan = json.loads((out/'run_plan.json').read_text())
    step = int(plan['final_checkpoint_step'])
    protected_steps = plan.get('protected_checkpoint_steps', [step])
    for protected_step in protected_steps:
        if protected_step != step and not (out/f'protected_checkpoints/step-{protected_step}/.complete').is_file():
            raise RuntimeError(f'Missing protected checkpoint for step {protected_step}')
    record = pin_checkpoint(method,out,step) if step in protected_steps else checkpoint_record(method,out,step)
    save_json(out/'.training_complete',record)
    print('[baseline_complete] '+json.dumps(record),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('prepare','stage','train','finalize'))
    parser.add_argument('--method',choices=('standard','dino'),required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--recipe',type=Path,default=ROOT/'configs/train/train_fixed_actions_main120_standard_dino_7300.yaml')
    parser.add_argument('--runtime-config',type=Path)
    parser.add_argument('--frame-cache',type=Path)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.phase == 'prepare': prepare(args.recipe.resolve(),args.method,out)
    elif args.phase == 'stage': stage_frames(out,args.frame_cache.resolve())
    elif args.phase == 'train': train(args.method,out,args.runtime_config.resolve(),args.frame_cache)
    else: finalize(args.method,out)


if __name__ == '__main__':
    main()
