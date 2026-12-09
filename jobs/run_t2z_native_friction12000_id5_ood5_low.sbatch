#!/usr/bin/env bash
#SBATCH --job-name=t2z-native12000-10env
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --qos=yejin
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.err

set -euo pipefail
ROOT=/afs/ir/users/c/y/cyzhou05/TTT-Physics
BWM="$ROOT/repos/BWM-Adapt"
SIM="$ROOT/envs/t2z_friction_repro_20261117/repos/TTT4dynamics/.venv/bin/python"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=8
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
unset MUJOCO_EGL_DEVICE_ID
cd "$BWM"
nvidia-smi
# The NVIDIA-only EGL enumeration is distinct from Slurm's physical GPU IDs.
MUJOCO_EGL_DEVICE_ID="$("$SIM" - <<'PY'
import ctypes as C
lib = C.CDLL('libEGL.so.1')
lib.eglGetProcAddress.argtypes = [C.c_char_p]
lib.eglGetProcAddress.restype = C.c_void_p
query = C.CFUNCTYPE(C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))(lib.eglGetProcAddress(b'eglQueryDevicesEXT'))
strings = C.CFUNCTYPE(C.c_char_p, C.c_void_p, C.c_int)(lib.eglGetProcAddress(b'eglQueryDeviceStringEXT'))
items, count = (C.c_void_p * 32)(), C.c_int()
if not query(32, items, C.byref(count)) or count.value != 1:
    raise RuntimeError(f'Refusing ambiguous NVIDIA EGL devices: {count.value}')
if b'EGL_NV_device_cuda' not in (strings(items[0], 0x3055) or b''):
    raise RuntimeError('Allocated EGL device is not an accessible NVIDIA GPU')
print(0)
PY
)"
export MUJOCO_EGL_DEVICE_ID
CACHE="/tmp/$USER/bwm_shared_cache"
mkdir -p "$CACHE"
export CACHE
export WAN_SOURCE="$BWM/models/Wan2.2-TI2V-5B"
export CHECKPOINT_SOURCE="$BWM/outputs/friction80_fixed_actions_mainview_c32_2gpu_6e8a_active35_20261108/protected_checkpoints/step-12000/step-12000.safetensors"
# Reuse complete official WAN bundles and stage only this uniquely keyed full
# trained checkpoint. No cleanup, pruning, or deletion of other caches occurs.
.venv/bin/python -u - <<'PY'
import fcntl, hashlib, json, os
from pathlib import Path
import shutil
cache, source = Path(os.environ['CACHE']), Path(os.environ['WAN_SOURCE']).resolve()
checkpoint = Path(os.environ['CHECKPOINT_SOURCE']).resolve()
files = [(p.relative_to(source), p.stat().st_size) for p in source.rglob('*')
         if p.is_file() and '.cache' not in p.parts and '.git' not in p.parts]
def ready(root):
    return all((root/p).is_file() and (root/p).stat().st_size == size for p,size in files)
with (cache / '.t2z-native-stage.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    candidates=[]
    for directory, children, names in os.walk(cache):
        if len(Path(directory).relative_to(cache).parts) >= 3:
            children[:]=[]
        if 'Wan2.2_VAE.pth' in names:
            candidates.append(Path(directory))
    wan=next((p for p in candidates if ready(p)),None)
    required=checkpoint.stat().st_size + (0 if wan else sum(size for _,size in files))
    if shutil.disk_usage(cache).free < required + 10*1024**3:
        raise RuntimeError('Insufficient node /tmp capacity; all existing caches are preserved')
    if wan is None:
        wan=cache/'Wan2.2-TI2V-5B-native'
        if wan.exists():
            raise RuntimeError('An incomplete official WAN cache exists; preserving it')
        temporary=cache/('Wan2.2-TI2V-5B-native.partial-'+os.environ['SLURM_JOB_ID'])
        temporary.mkdir(exist_ok=True)
        for relative,size in files:
            target=temporary/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists() or target.stat().st_size != size:
                shutil.copy2(source/relative,target)
        if not ready(temporary):
            raise RuntimeError('WAN staging is incomplete')
        temporary.rename(wan)
    key=hashlib.sha256(str(checkpoint).encode()).hexdigest()[:16]
    model=cache/('friction-main120-step12000-'+key+'.safetensors')
    if not model.exists() or model.stat().st_size != checkpoint.stat().st_size:
        temporary=cache/(model.name+'.partial-'+os.environ['SLURM_JOB_ID'])
        shutil.copy2(checkpoint,temporary)
        temporary.replace(model)
    receipt={'model_paths':str(wan),'checkpoint':str(model)}
    (cache/('t2z-native-paths-'+os.environ['SLURM_JOB_ID']+'.json')).write_text(json.dumps(receipt))
    print('native staged resources',json.dumps(receipt),flush=True)
PY
WAN="$(.venv/bin/python -c 'import json,os; from pathlib import Path; print(json.loads((Path(os.environ["CACHE"])/("t2z-native-paths-"+os.environ["SLURM_JOB_ID"]+".json")).read_text())["model_paths"])')"
MODEL="$(.venv/bin/python -c 'import json,os; from pathlib import Path; print(json.loads((Path(os.environ["CACHE"])/("t2z-native-paths-"+os.environ["SLURM_JOB_ID"]+".json")).read_text())["checkpoint"])')"
.venv/bin/python -u scripts/evaluation/evaluate_t2z_native_friction12000.py \
    --checkpoint "$MODEL" --model-paths "$WAN"
