#!/usr/bin/env bash
#SBATCH --job-name=t2z-native-frame65
#SBATCH --account=yejin
#SBATCH --partition=yejin-lo
#SBATCH --qos=yejin
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=80G|141G|180G
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --no-requeue
#SBATCH --output=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.out
#SBATCH --error=/afs/ir/users/c/y/cyzhou05/TTT-Physics/repos/BWM-Adapt/logs/%x-%j.err

set -euo pipefail
ROOT=/afs/ir/users/c/y/cyzhou05/TTT-Physics
SIM_ROOT=/hai/scratch/cyzhou05/projects/TTT-Physics/envs/t2z_friction_repro_20261117/repos/TTT4dynamics
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=4
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [[ ! -f "$__EGL_VENDOR_LIBRARY_FILENAMES" ]]; then
    printf 'The NVIDIA EGL vendor manifest is missing\n' >&2
    exit 2
fi
unset MUJOCO_EGL_DEVICE_ID
# Slurm's physical GPU number is not an EGL enumeration index.  With only the
# NVIDIA vendor enabled, require exactly one accessible native device instead.
MUJOCO_EGL_DEVICE_ID="$("$SIM_ROOT/.venv/bin/python" - <<'PY'
import ctypes as C
library = C.CDLL('libEGL.so.1')
library.eglGetProcAddress.argtypes = [C.c_char_p]
library.eglGetProcAddress.restype = C.c_void_p
query = C.CFUNCTYPE(C.c_uint, C.c_int, C.POINTER(C.c_void_p), C.POINTER(C.c_int))(
    library.eglGetProcAddress(b'eglQueryDevicesEXT'))
strings = C.CFUNCTYPE(C.c_char_p, C.c_void_p, C.c_int)(
    library.eglGetProcAddress(b'eglQueryDeviceStringEXT'))
devices = (C.c_void_p * 32)()
count = C.c_int()
if not query(32, devices, C.byref(count)) or count.value != 1:
    raise RuntimeError(f'Refusing ambiguous NVIDIA EGL device count: {count.value}')
if b'EGL_NV_device_cuda' not in (strings(devices[0], 0x3055) or b''):
    raise RuntimeError('The single EGL device is not an accessible NVIDIA CUDA GPU')
print(0)
PY
)"
export MUJOCO_EGL_DEVICE_ID
cd "$ROOT/repos/T2-z"
nvidia-smi
"$ROOT/repos/BWM-Adapt/.venv/bin/python" -u scripts/audit_native_friction_frame65.py \
    --source-root "$SIM_ROOT" \
    --simulator-python "$SIM_ROOT/.venv/bin/python" \
    --reference-dataset "$ROOT/datasets/pushbox/libero_push_box_fixed_actions_segmented80_10action_hidden_main120_mjpeg_lerobot_2026-11-08_hai-machine" \
    --friction-mu 0.002 0.08 0.2 \
    --output "$ROOT/repos/BWM-Adapt/outputs/audit_t2z_friction_alignment_20261117/native_frame65_${SLURM_JOB_ID}"
