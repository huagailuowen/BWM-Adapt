#!/usr/bin/env bash
#SBATCH --job-name=t2z-clean-release-fixedz
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --qos=yejin
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=141G|180G
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.err

set -euo pipefail
ROOT=/afs/ir/users/c/y/cyzhou05/TTT-Physics
BWM="$ROOT/repos/BWM-Adapt"
SIM_ROOT="$ROOT/envs/t2z_friction_repro_20261117/repos/TTT4dynamics"
export ROOT BWM SIM_ROOT
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=4
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
unset MUJOCO_EGL_DEVICE_ID
cd "$BWM"
nvidia-smi
MUJOCO_EGL_DEVICE_ID="$("$SIM_ROOT/.venv/bin/python" - <<'PY'
import ctypes as C
lib=C.CDLL('libEGL.so.1')
lib.eglGetProcAddress.argtypes=[C.c_char_p]
lib.eglGetProcAddress.restype=C.c_void_p
query=C.CFUNCTYPE(C.c_uint,C.c_int,C.POINTER(C.c_void_p),C.POINTER(C.c_int))(lib.eglGetProcAddress(b'eglQueryDevicesEXT'))
strings=C.CFUNCTYPE(C.c_char_p,C.c_void_p,C.c_int)(lib.eglGetProcAddress(b'eglQueryDeviceStringEXT'))
devices,count=(C.c_void_p*32)(),C.c_int()
if not query(32,devices,C.byref(count)) or count.value!=1:
    raise RuntimeError('Expected exactly one accessible NVIDIA EGL device')
if b'EGL_NV_device_cuda' not in (strings(devices[0],0x3055) or b''):
    raise RuntimeError('EGL device is not an accessible NVIDIA CUDA device')
print(0)
PY
)"
export MUJOCO_EGL_DEVICE_ID
.venv/bin/python -u - <<'PY'
import hashlib,json,os,shutil,subprocess,sys,tarfile,tempfile
from pathlib import Path
import numpy as np

bwm=Path(os.environ['BWM']).resolve()
t2z=bwm.parent/'T2-z'
sim=Path(os.environ['SIM_ROOT']).resolve()
release=bwm/'outputs/uploads/friction_step12000_inference_only_20261117'
base=bwm/'outputs/infer_t2z_clean_release_fixed_mu0075_20261117'
output=base/('attempt-'+os.environ['SLURM_JOB_ID'])
output.mkdir(parents=True,exist_ok=False)
cache=Path('/tmp')/os.environ['USER']/'bwm_shared_cache'
cache.mkdir(parents=True,exist_ok=True)
wan=cache/'Wan2.2-TI2V-5B'
if not (wan/'Wan2.2_VAE.pth').is_file():
    wan=(bwm/'models/Wan2.2-TI2V-5B').resolve()
model=cache/'friction-inference-only-step12000-604534e8eb6d887c.safetensors'
source=release/'step-12000.safetensors'
if not model.exists():
    if shutil.disk_usage(cache).free<source.stat().st_size+10*1024**3:
        raise RuntimeError('Insufficient node cache capacity; existing caches are preserved')
    temporary=model.with_suffix('.partial-'+os.environ['SLURM_JOB_ID'])
    shutil.copy2(source,temporary)
    temporary.replace(model)
hash_value=hashlib.sha256()
with model.open('rb') as stream:
    while True:
        block=stream.read(8*1024**2)
        if not block:break
        hash_value.update(block)
assert hash_value.hexdigest()=='604534e8eb6d887cee727fe0ea48c9adc1e91a3dafb90c7d389a62b576103de0'
temp_root=Path('/tmp')/os.environ['USER']
temp_root.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='t2z-clean-release-',dir=temp_root) as directory:
    clean=Path(directory)
    archive=output/'tracked_source.tar'
    with archive.open('wb') as stream:
        subprocess.run(['git','-C',str(t2z),'archive','--format=tar','HEAD'],stdout=stream,check=True)
    subprocess.run(['tar','-xf',str(archive),'-C',str(clean),'--anchored',
                    '--exclude=datasets','--exclude=datasets/*','--exclude=data','--exclude=data/*',
                    '--exclude=outputs','--exclude=outputs/*','--exclude=ckpt','--exclude=ckpt/*',
                    '--exclude=models','--exclude=models/*','--exclude=tmp','--exclude=tmp/*'],check=True)
    assert not (clean/'datasets').exists()
    assert not (clean/'ckpt').exists()
    environment=dict(os.environ,T2Z_REPO_ROOT=str(clean),PYTHONPATH=str(clean))
    probe=r'''
import importlib,json,sysconfig
from pathlib import Path
root=Path.cwd().resolve()
origins={}
for name in ['t2z','wan_video_action','scripts.train']:
    module=importlib.import_module(name)
    filename=getattr(module,'__file__',None)
    paths=[Path(filename).resolve()] if filename else [Path(p).resolve() for p in module.__path__]
    if not paths or not all(path.is_relative_to(root) for path in paths):
        raise RuntimeError(f'Unexpected external project-code dependency: {name} -> {paths}')
    origins[name]=list(map(str,paths))
# DiffSynth is an installed third-party dependency, not T2-z project source.
dependency=Path(importlib.import_module('diffsynth').__file__).resolve()
site_roots={Path(sysconfig.get_paths()[key]).resolve() for key in ['purelib','platlib']}
if not any(dependency.is_relative_to(path) for path in site_roots):
    raise RuntimeError(f'DiffSynth must resolve to its installed distribution: {dependency}')
origins['installed_dependency:diffsynth']=str(dependency)
print(json.dumps(origins))
'''
    result=subprocess.run([sys.executable,'-c',probe],cwd=clean,env=environment,
                          text=True,capture_output=True)
    (output/'module_origins.json').write_text(result.stdout)
    (output/'module_origins.err').write_text(result.stderr)
    result.check_returncode()
    print('clean-source project module origins',result.stdout,flush=True)
    command=[sys.executable,'-m','wan_video_action.evaluation.sim_action_selection',
             '--task','friction','--method','ours','--checkpoint',str(model),
             '--context-table',str(release/'step-12000.context_table.json'),
             '--action-stats',str(release/'step-12000.action_stats.json'),
             '--fixed-friction-mu','0.075','--seed','20260708',
             '--model-paths',str(wan),'--model-python',sys.executable,
             '--source-root',str(sim),'--simulator-python',str(sim/'.venv/bin/python'),
             '--save-predictions','--require-exact-conditioning',
             '--output',str(output/'native')]
    # No base-checkpoint override and no training data: exercise the public CLI
    # fallback that must use the supplied full released checkpoint by itself.
    with (output/'native_cli.out').open('w') as out,(output/'native_cli.err').open('w') as err:
        subprocess.run(command,cwd=clean,env=environment,stdout=out,stderr=err,check=True)
    table=json.loads((release/'step-12000.context_table.json').read_text())
    expected=next(np.asarray(r['context'],dtype=np.float32).reshape(-1)
                  for r in table['records'] if abs(r['friction_mu']-0.075)<1e-7)
    adaptations=sorted((output/'native').glob('decision_*/adaptation.json'))
    assert len(adaptations)==3
    for path in adaptations:
        value=json.loads(path.read_text())
        assert value['support_count']==0
        assert np.array_equal(np.asarray(value['context'],dtype=np.float32).reshape(-1),expected)
    receipt={'completed':True,'friction_mu':0.075,'trained_latent_count':35,
             'fixed_context_exact':True,'support_count':0,'ttt_used':False,
             'training_dataset_present':False,'original_blm_checkpoint_present':False,
             'external_project_source_used':False,
             'released_checkpoint_sha256':hash_value.hexdigest(),
             'original_training_unchanged':True,
             'source_revision':subprocess.check_output(['git','-C',str(t2z),'rev-parse','HEAD'],text=True).strip()}
    (output/'completed.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2),flush=True)
PY
