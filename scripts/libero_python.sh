#!/usr/bin/env bash
set -euo pipefail
FREESPEED_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LIBERO_ROOT="${LIBERO_ROOT:-$FREESPEED_ROOT/third_party/LIBERO}"
LIBERO_PYTHON="${LIBERO_PYTHON:-/home/noe_tmp123/miniconda3/envs/openpi/bin/python}"
export PYTHONPATH="$FREESPEED_ROOT:$LIBERO_ROOT:$FREESPEED_ROOT/../pts/src${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$FREESPEED_ROOT/artifacts/libero_config}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-$MUJOCO_GL}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
exec "$LIBERO_PYTHON" "$@"
