#!/usr/bin/env bash
set -euo pipefail
export NODE_RANK=$SLURM_NODEID
export CUDA_VISIBLE_DEVICES=0,1,2,3 JAX_PLATFORMS=cuda
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_experimental_use_ragged_dot_fusion=true"
export XLA_PYTHON_CLIENT_ALLOCATOR=platform XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.98
export JAX_LOG_COMPILES=1 JAX_EXPLAIN_CACHE_MISSES=1 PYTHONUNBUFFERED=1
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1
export XLA_PJRT_GPU_HOST_MEMORY_PREALLOCATE=false XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=1024
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
if [[ "$RUN_PHASE" == probe ]]; then
  nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv > "/benchmark/events/gpu-headroom.rank$NODE_RANK.txt"
  cat /proc/meminfo > "/benchmark/events/host-memory.rank$NODE_RANK.txt"
  python3 -u /harness/probe.py > "/benchmark/events/probe.rank$NODE_RANK.log" 2>&1
  exit
fi
arm=${RUN_PHASE%_*}
python3 /harness/prepare_runtime.py "$arm"
export PR_COMMIT=baseline
if [[ "$arm" == pr6640 ]]; then export PR_COMMIT=e3c7e9e4f23e3f596dbc0e20df42446fb248192f; fi
export JAX_COMPILATION_CACHE_DIR="/benchmark/cache-$arm"
export RESTART_PHASE_EPOCH
RESTART_PHASE_EPOCH=$(date +%s.%N)
python3 -u /harness/benchmark.py "$RUN_PHASE" > "/benchmark/events/$RUN_PHASE.rank$NODE_RANK.log" 2>&1
