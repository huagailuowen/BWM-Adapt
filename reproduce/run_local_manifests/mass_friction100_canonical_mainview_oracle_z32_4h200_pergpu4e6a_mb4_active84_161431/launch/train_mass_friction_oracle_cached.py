#!/usr/bin/env python3
"""Canonical mass/friction oracle with the established sampler and VAE cache.

Physical inputs stay fixed. Only the shared oracle MLP is optimized in C
phases; model phases freeze that MLP after the initial 300-step joint warmup.
Noise, timesteps, action embeddings and oracle embeddings are never cached.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from datetime import timedelta

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]

import accelerate
from accelerate.utils import DistributedDataParallelKwargs, InitProcessGroupKwargs
import numpy as np
import torch
from safetensors.torch import save_file

from train_event80_oracle_friction import OracleTrainingModule
from train_stage1_grouped_context import (
    _curriculum_phase_for_step, _metadata_index, _nested_uniform_group_order,
    _sample_update_indices, add_grouped_context_config, build_dataset,
)
from train import wan_parser
from wan_video_action.grouped_tensor_batch import grouped_tensor_batch_loss
from wan_video_action.parsers import merge_yaml_and_args, prepare_runtime_config
from wan_video_action.utils import set_global_seed


class OracleModule(OracleTrainingModule):
    def get_pipeline_inputs(self, data):
        self.cache_index = int(data['_cache_index'])
        self.cache_call = 0
        data = data.copy()
        data['physical_context'] = torch.tensor(
            [float(data['target_mass_kg']), float(data['target_table_friction_mu'])],
            device=self.pipe.device, dtype=self.pipe.torch_dtype,
        ).reshape(1, 1, 2)
        return super().get_pipeline_inputs(data)

    def _prepare_pipeline_inputs(self, data):
        inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        return inputs

    def forward(self, data, inputs=None):
        if isinstance(data, list):
            return grouped_tensor_batch_loss(self, data)
        return super().forward(data, inputs=inputs)


class CachedDataset:
    def __init__(self, source, local):
        self.source = source
        self.frames = np.load(local / 'input_cache/frames.npy', mmap_mode='r')
        self.templates = {}
        self.fetch_seconds = 0.0
        source.main_data_operator = self.decode

    def __len__(self):
        return len(self.source)

    def video(self, index):
        tensor = torch.tensor(self.frames[index], dtype=torch.float32)
        return tensor.permute(3, 0, 1, 2).contiguous().unsqueeze(0).mul_(2.0/255.0).sub_(1).pin_memory()

    def decode(self, payload):
        items = payload if isinstance(payload, (list, tuple)) else [payload]
        if len(items) != 1:
            raise ValueError('This experiment uses only the main camera.')
        item = items[0]
        if int(item.get('start_frame', 0)) != 0 or int(item.get('end_frame', 60)) != 60:
            raise ValueError('The immutable frame cache requires frames 0..60.')
        return self.video(int(Path(item['data']).stem.split('_')[-1]))

    def __getitem__(self, index):
        started = time.perf_counter()
        if index not in self.templates:
            data = self.source[index]
            video = data.pop('video')
            if torch.is_tensor(data.get('action')):
                data['action'] = data['action'].pin_memory()
            self.templates[index] = data
        else:
            video = self.video(index)
        self.fetch_seconds += time.perf_counter() - started
        return {**self.templates[index], 'video': video, '_cache_index': index}


def prepare_vae_cache(accelerator, model, dataset, local):
    if any(parameter.requires_grad for parameter in model.pipe.vae.parameters()):
        raise ValueError('VAE weights must remain frozen for latent caching.')
    original_encode = model.pipe.vae.encode
    values = {}
    state = {'preparing': True, 'hits': 0}

    def encode(*args, **kwargs):
        key = model.cache_index, model.cache_call
        model.cache_call += 1
        if state['preparing']:
            result = original_encode(*args, **kwargs)
            values[key] = result.detach().cpu()
            return result
        if key not in values:
            raise RuntimeError(f'Missing frozen VAE cache entry {key}.')
        state['hits'] += 1
        return values[key].to(device=model.pipe.device, non_blocking=True)

    model.pipe.vae.encode = encode
    directory = local / 'input_cache/vae'
    directory.mkdir(parents=True, exist_ok=True)
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(accelerator.device)
    started = time.monotonic()
    model.eval()
    try:
        with torch.no_grad():
            for count, index in enumerate(range(accelerator.process_index, len(dataset), accelerator.num_processes), 1):
                model._prepare_pipeline_inputs(dataset[index])
                if model.cache_call != 2:
                    raise RuntimeError('Expected independent full-clip and first-frame VAE encodings.')
                outputs = [values.pop((index, call)) for call in range(2)]
                temporary = directory / f'.episode{index:06d}.partial'
                torch.save(outputs, temporary)
                os.replace(temporary, directory / f'episode{index:06d}.pt')
                if count % 25 == 0:
                    print(f'[vae_precompute] rank={accelerator.process_index} clips={count}', flush=True)
        accelerator.wait_for_everyone()
        for index in range(len(dataset)):
            outputs = torch.load(directory / f'episode{index:06d}.pt', map_location='cpu', weights_only=True)
            for call, value in enumerate(outputs):
                values[index, call] = value.pin_memory()
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng, accelerator.device)
        model.train()
        model.pipe.vae.eval()
    state['preparing'] = False
    print(f'[vae_cache_ready] rank={accelerator.process_index} entries={len(values)} seconds={time.monotonic()-started:.1f}', flush=True)
    return state


def set_phase(model, phase, step, initial_steps):
    context_phase = phase in ('new_context', 'new_context_mid', 'all_context', 'context')
    for name, parameter in model.named_parameters():
        mapper = name.startswith('pipe.physical_context_encoder.oracle_mapper.')
        enabled = name in model.checkpoint_names and (
            (mapper and (context_phase or step <= initial_steps)) or
            (not mapper and phase == 'model')
        )
        parameter.requires_grad_(enabled)
    model.pipe.vae.eval()


def context_payload(model, rows_by_group, order, phase, step):
    mapper = model.pipe.physical_context_encoder.oracle_mapper
    parameter = next(mapper.parameters())
    groups = sorted(rows_by_group)
    raw = torch.tensor([[rows_by_group[group]['target_mass_kg'], rows_by_group[group]['target_table_friction_mu']]
                        for group in groups], device=parameter.device, dtype=parameter.dtype)
    with torch.no_grad():
        contexts = mapper(raw).float().cpu().tolist()
    active = set(order[:int(phase['active_count'])])
    return {
        'step': step, 'source': 'shared_oracle_mass_friction_mlp',
        'normalization': {'mass': 'mass_kg / 2.0', 'friction': 'mu / 0.25', 'clipping': False},
        'mapper_architecture': 'Linear(2,128),SiLU,Linear(128,32),Sigmoid',
        'context_shape': [len(groups), 1, 32], 'num_groups': len(groups),
        'active_environment_ids': order[:int(phase['active_count'])],
        'records': [{'friction_mu': float(group), 'environment_group_id': group,
                     'target_mass_kg': rows_by_group[group]['target_mass_kg'],
                     'target_table_friction_mu': rows_by_group[group]['target_table_friction_mu'],
                     'is_active_training_environment': group in active, 'context': [context]}
                    for group, context in zip(groups, contexts)],
    }


def atomic_json(path, payload):
    temporary = path.with_name(f'.{path.name}.partial-{os.getpid()}')
    temporary.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(temporary, path)


def save_checkpoint(accelerator, wrapped, args, local, rows_by_group, order, phase, step, protect=False):
    accelerator.wait_for_everyone()
    state = accelerator.get_state_dict(wrapped)
    if accelerator.is_main_process:
        model = accelerator.unwrap_model(wrapped)
        exported = model.export_trainable_state_dict(state, remove_prefix=args.remove_prefix_in_ckpt)
        if not any('oracle_mapper.net.0.weight' in name for name in exported):
            raise RuntimeError('Refusing a checkpoint without the oracle mapper.')
        output = Path(args.output_path)
        staging = local / 'checkpoint_staging' / f'step-{step}'
        staging.mkdir(parents=True, exist_ok=False)
        name = f'step-{step}.safetensors'
        context_name = f'step-{step}.context_table.json'
        save_file({key: value.detach().cpu().contiguous() for key, value in exported.items()}, str(staging / name))
        atomic_json(staging / context_name, context_payload(model, rows_by_group, order, phase, step))
        publish = output / f'.publish-step-{step}'
        publish.mkdir(exist_ok=False)
        for filename in (name, context_name):
            shutil.copy2(staging / filename, publish / filename)
        os.replace(publish / name, output / name)
        os.replace(publish / context_name, output / context_name)
        (output / f'.{name}.complete').write_text(name + '\n')
        publish.rmdir()
        shutil.rmtree(staging)
        if protect:
            protected = output / 'protected_checkpoints' / f'step-{step}'
            protected.mkdir(parents=True, exist_ok=False)
            for filename in (name, context_name):
                try:
                    os.link(output / filename, protected / filename)
                except OSError:
                    shutil.copy2(output / filename, protected / filename)
            (protected / '.complete').write_text(f'paired_step={step}\n')
        if args.checkpoint_keep_last > 0:
            checkpoints = sorted(output.glob('step-*.safetensors'), key=lambda path: int(path.stem.split('-')[1]))
            for path in checkpoints[:-args.checkpoint_keep_last]:
                path.unlink()
                path.with_suffix('.context_table.json').unlink(missing_ok=True)
                path.with_name(f'.{path.name}.complete').unlink(missing_ok=True)
        print(f'[checkpoint] paired model+oracle_mapper+derived_Z step={step} protected={protect}', flush=True)
    accelerator.wait_for_everyone()


def main():
    parser = add_grouped_context_config(wan_parser())
    args = parser.parse_args()
    args = merge_yaml_and_args(args.config, parser, args) if args.config else args
    if not args.physical_context_oracle_mass_friction or args.physical_context_oracle_friction:
        raise ValueError('Expected the joint mass/friction oracle mode only.')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError('This run requires four visible GPUs.')
    if (args.grouped_context_friction_groups_per_update, args.grouped_context_actions_per_update,
        args.grouped_context_microbatches_per_update, args.grouped_context_tensor_batch_size) != (4, 6, 24, 4):
        raise ValueError('Expected 4env x 6action per rank with tensor microbatch four.')
    if args.gradient_accumulation_steps != 1 or args.video_light_augmentation_enabled:
        raise ValueError('Use explicit logical-batch accumulation and immutable pixels.')
    set_global_seed(args.seed)
    torch.set_num_threads(4)
    accelerator = accelerate.Accelerator(mixed_precision=args.mixed_precision, kwargs_handlers=[
        DistributedDataParallelKwargs(find_unused_parameters=True), InitProcessGroupKwargs(timeout=timedelta(hours=1)),
    ])
    if accelerator.num_processes != 4:
        raise RuntimeError('Expected exactly four distributed ranks.')
    local = Path(os.environ['MF_TRAIN_LOCAL_ROOT'])
    output = Path(args.output_path)
    runtime = prepare_runtime_config(args)
    source = build_dataset(args, runtime)
    grouped, rows = _metadata_index(args.dataset_metadata_path)
    if len(rows) != 900 or len(grouped) != 100:
        raise ValueError('Expected the canonical 100 x 9 mass/friction dataset.')
    rows_by_group = {int(row['environment_group_id']): row for row in rows}
    order = _nested_uniform_group_order(100, 12, 84)
    dataset = CachedDataset(source, local)
    model = OracleModule(
        model_paths=json.dumps(runtime['model_paths_list']), tokenizer_path=runtime['tokenizer_path'],
        enable_text=args.enable_text, trainable_models=args.trainable_models, ckpt_path=args.ckpt_path,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        modules=runtime['modules'], task=args.task, device=accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary, min_timestep_boundary=args.min_timestep_boundary,
        num_history_frames=args.num_history_frames, args=args,
    ).to(accelerator.device)
    cache = prepare_vae_cache(accelerator, model, dataset, local)
    parameters = list(model.named_parameters())
    mapper_parameters = [p for name, p in parameters if name in model.checkpoint_names and 'oracle_mapper.' in name]
    other_parameters = [p for name, p in parameters if name in model.checkpoint_names and 'oracle_mapper.' not in name]
    optimizer = torch.optim.AdamW([
        {'name': 'model', 'params': other_parameters, 'lr': args.learning_rate, 'weight_decay': args.weight_decay},
        {'name': 'mapper', 'params': mapper_parameters, 'lr': args.grouped_context_lr, 'weight_decay': args.grouped_context_weight_decay},
    ])
    model, optimizer = accelerator.prepare(model, optimizer)
    if accelerator.is_main_process:
        atomic_json(output / 'curriculum_group_order.json', {'group_order': order, 'active_limit': 84})
        atomic_json(output / 'oracle_protocol.json', {
            'source_checkpoint': args.ckpt_path, 'input_order': ['target_mass_kg', 'target_table_friction_mu'],
            'normalization': ['mass_kg / 2.0', 'mu / 0.25'], 'clipping': False,
            'input_layernorm': False, 'oracle_mapper_lr': args.grouped_context_lr,
            'model_lr': args.learning_rate, 'warmup_steps': 100, 'joint_initial_steps': 300,
            'per_gpu_logical_batch': 24, 'global_batch': 96, 'tensor_microbatch': 4,
            'latent_table_is_derived_not_independent_parameters': True,
        })
    started = time.monotonic()
    last_saved_at = started
    last_saved = 0
    previous_phase = None
    deadline = float(os.environ.get('BWM_ORACLE_DEADLINE', '0'))
    for step in range(1, args.grouped_context_structured_updates + 1):
        began = time.perf_counter()
        phase_info = _curriculum_phase_for_step(args, order, step)
        phase = phase_info['phase']
        base = accelerator.unwrap_model(model)
        set_phase(base, phase, step, args.grouped_context_curriculum_initial_model_steps)
        context_phase = phase in ('new_context', 'new_context_mid', 'all_context', 'context')
        warmup = min(1.0, step / float(args.grouped_context_model_lr_warmup_steps))
        model_lr = args.learning_rate * warmup if phase == 'model' else 0.0
        mapper_lr = args.grouped_context_lr * warmup if context_phase or step <= 300 else 0.0
        for group in optimizer.param_groups:
            group['lr'] = model_lr if group['name'] == 'model' else mapper_lr
        key = (phase_info['round'], phase, phase_info['phase_start'])
        if accelerator.is_main_process and key != previous_phase:
            print(f'[phase] step={step} phase={phase} active={phase_info["active_count"]} model_lr={model_lr:g} mapper_lr={mapper_lr:g}', flush=True)
        previous_phase = key
        indices = _sample_update_indices(
            grouped_indices=grouped, rows=rows, accelerator=accelerator, args=args,
            update_idx=step-1, friction_groups=4, actions_per_update=6, microbatches_per_update=24,
            allowed_friction_values=[float(index) for index in phase_info['sample_group_indices']],
        )
        if len(indices) != 24:
            raise ValueError('Each rank must contribute exactly 24 clips.')
        optimizer.zero_grad(set_to_none=True)
        local_loss = torch.zeros((), device=accelerator.device)
        fetch_before, hits_before = dataset.fetch_seconds, cache['hits']
        for position in range(0, 24, 4):
            sync = accelerator.no_sync(model) if position + 4 < 24 else contextlib.nullcontext()
            with sync:
                loss = model([dataset[index] for index in indices[position:position+4]])
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError(f'Non-finite loss at step {step}.')
                accelerator.backward(loss / 6.0)
                local_loss += loss.detach().float() / 6.0
        accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        mean_loss = accelerator.reduce(local_loss, reduction='mean')
        elapsed = time.perf_counter() - began
        if accelerator.is_main_process and step % args.log_steps == 0:
            record = {'step': step, 'phase': phase, 'active_count': phase_info['active_count'],
                      'loss': float(mean_loss), 'model_lr': model_lr, 'mapper_lr': mapper_lr,
                      'step_seconds_excluding_save': elapsed,
                      'cpu_fetch_seconds': dataset.fetch_seconds-fetch_before,
                      'vae_cache_hits': cache['hits']-hits_before,
                      'elapsed_seconds': time.monotonic()-started}
            with (output / 'losses.jsonl').open('a') as handle:
                handle.write(json.dumps(record)+'\n')
            print('[train] '+json.dumps(record), flush=True)
        phase_end = step == int(phase_info['phase_end'])
        if accelerator.is_main_process and phase_end:
            atomic_json(output / f'phase-step-{step:06d}-{phase}.context_table.json',
                        context_payload(base, rows_by_group, order, phase_info, step))
        flags = torch.tensor([
            int(accelerator.is_main_process and time.monotonic()-last_saved_at >= args.checkpoint_save_minutes*60),
            int(accelerator.is_main_process and deadline > 0 and time.time() >= deadline),
        ], device=accelerator.device, dtype=torch.int32)
        torch.distributed.broadcast(flags, src=0)
        stop = bool(flags[1].item())
        if step % args.save_steps == 0 or (phase_end and phase == 'model') or bool(flags[0].item()) or stop or step == 7300:
            save_checkpoint(accelerator, model, args, local, rows_by_group, order, phase_info, step,
                            protect=step == 7300 or stop)
            last_saved, last_saved_at = step, time.monotonic()
        if stop:
            break
    if last_saved != step:
        save_checkpoint(accelerator, model, args, local, rows_by_group, order, phase_info, step, protect=True)
    accelerator.end_training()


if __name__ == '__main__':
    main()
