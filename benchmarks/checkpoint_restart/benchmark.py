# Copyright 2023–2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# pylint: disable=line-too-long, disable=bare-except, consider-using-generator
"""Time checkpoint save and restart with the MaxText and Orbax shipped in the image."""

# The pinned runtime has no public read-completion or restore-reuse observer.
# pylint: disable=protected-access

import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import socket
import sys
import time

PHASE = sys.argv[1]
RANK = int(os.environ["NODE_RANK"])
START_EPOCH = float(os.environ["RESTART_PHASE_EPOCH"])
ROOT = Path("/benchmark")
EVENTS = (ROOT / "events" / f"{PHASE}.rank{RANK}.jsonl").open("w", buffering=1)


def event(name, started=None, *, ended=None, **details):
  """Write one rank-local event using a monotonic clock for durations."""
  if ended is None:
    ended = time.perf_counter()
  row = {
      "event": name,
      "phase": PHASE,
      "rank": RANK,
      "host": socket.gethostname(),
      "epoch": time.time(),
      "end": ended,
      **details,
  }
  if started is not None:
    row.update(start=started, seconds=ended - started)
  EVENTS.write(json.dumps(row) + "\n")


imports_begin = time.perf_counter()
import jax
from jax._src import compilation_cache, compiler, lru_cache
from maxtext.common import checkpointing
from maxtext.trainers.pre_train import train
from maxtext.utils import globals as maxtext_globals
from maxtext.utils import maxtext_utils, train_utils
from orbax.checkpoint._src.serialization import serialization

event(
    "python_imports",
    imports_begin,
    launch_epoch=START_EPOCH,
    jax=jax.__version__,
    gpu_allocator=os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default"),
    gpu_memory_fraction=os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", "default"),
    orbax=importlib.metadata.version("orbax-checkpoint"),
    orbax_source=str(Path(serialization.__file__).resolve()),
    maxtext=str(Path(train.__file__).resolve()),
)

RESTORING = False


def time_call(owner, attr, label, predicate=lambda: True):
  """Observe an existing host call without adding synchronization."""
  original = getattr(owner, attr, None)
  if original is None:
    event("hook_unavailable", hook=attr)
    return

  @functools.wraps(original)
  def timed(*args, **kwargs):
    if not predicate():
      return original(*args, **kwargs)
    start = time.perf_counter()
    try:
      return original(*args, **kwargs)
    finally:
      event(label, start)

  setattr(owner, attr, timed)


class TimedBackend:
  """Delegate backend operations while timing executable loading."""

  def __init__(self, backend, key):
    self.backend = backend
    self.key = key

  def __getattr__(self, name):
    return getattr(self.backend, name)

  def deserialize_executable(self, *args, **kwargs):
    start = time.perf_counter()
    try:
      return self.backend.deserialize_executable(*args, **kwargs)
    finally:
      event("xla_executable_deserialize_and_load", start, key=self.key)


original_cache_get = compilation_cache.get_executable_and_time
cache_signature = inspect.signature(original_cache_get)


@functools.wraps(original_cache_get)
def cached_executable(*args, **kwargs):
  bound = cache_signature.bind(*args, **kwargs)
  key = bound.arguments.get("cache_key", "")
  bound.arguments["backend"] = TimedBackend(bound.arguments["backend"], key)
  start = time.perf_counter()
  result = original_cache_get(*bound.args, **bound.kwargs)
  event("jax_executable_cache_lookup", start, key=key, hit=result[0] is not None)
  return result


compilation_cache.get_executable_and_time = cached_executable
time_call(lru_cache.LRUCache, "get", "jax_cache_file_lookup_and_read")
time_call(compilation_cache, "decompress_executable", "jax_cache_decompress")
compile_hook = "backend_compile_and_load" if hasattr(compiler, "backend_compile_and_load") else "backend_compile"
time_call(compiler, compile_hook, "xla_compile_and_load_on_cache_miss")
original_initialize = jax.distributed.initialize


@functools.wraps(original_initialize)
def initialize_distributed(*args, **kwargs):
  """Verify the actual distributed topology after initialization."""
  start = time.perf_counter()
  original_initialize(*args, **kwargs)
  event("jax_distributed_initialize", start)
  devices = jax.devices()
  event(
      "device_topology",
      global_devices=len(devices),
      local_devices=jax.local_device_count(),
      processes=jax.process_count(),
      devices=[str(d) for d in devices],
  )
  if (len(devices), jax.local_device_count(), jax.process_count()) != (
      int(os.environ["NNODES"]) * 4,
      4,
      int(os.environ["NNODES"]),
  ):
    raise RuntimeError("Benchmark requires four GPUs per process and the requested total process count")


jax.distributed.initialize = initialize_distributed
time_call(train, "initialize", "maxtext_initialize")
time_call(train_utils, "setup_train_loop", "maxtext_training_setup")
time_call(train_utils, "aot_compile_step", "maxtext_train_step_lower_compile_or_load")
time_call(maxtext_utils, "load_compiled", "maxtext_explicit_binary_load")
time_call(maxtext_utils, "get_abstract_state", "maxtext_abstract_state")
time_call(checkpointing, "wait_until_finished", "checkpoint_wait_until_finished")
time_call(checkpointing, "save_checkpoint", "checkpoint_save")

if hasattr(serialization, "_read_shard"):
  original_read = serialization._read_shard

  @functools.wraps(original_read)
  async def read_shard(*args, **kwargs):
    start = time.perf_counter()
    value = await original_read(*args, **kwargs)
    event("orbax_read_and_decode_shard", start, bytes=value.nbytes)
    return value

  serialization._read_shard = read_shard
else:
  event("hook_unavailable", hook="serialization._read_shard")

time_call(jax, "device_put", "restore_device_put_dispatch", lambda: RESTORING)


original_load = checkpointing.ocp.load


@functools.wraps(original_load)
def load_checkpoint(path, abstract_state, *args, **kwargs):
  """Measure native checkpoint loading through restored-array readiness."""
  global RESTORING
  if str(path) != "/source/2":
    raise RuntimeError(f"Unexpected restore path: {path}")
  start = time.perf_counter()
  RESTORING = True
  try:
    restored = original_load(path, abstract_state, *args, **kwargs)
    returned = time.perf_counter()
    jax.block_until_ready(restored)
    ready = time.perf_counter()
  finally:
    RESTORING = False
  arrays = [x for x in jax.tree.leaves(restored) if isinstance(x, jax.Array)]
  event(
      "orbax_restore",
      start,
      ended=ready,
      step=2,
      local_bytes=sum(shard.data.nbytes for x in arrays for shard in x.addressable_shards),
      memory_kinds=sorted({str(x.sharding.memory_kind) for x in arrays}),
  )
  event("orbax_restore_return_to_ready", returned, ended=ready)
  return restored


checkpointing.ocp.load = load_checkpoint

if hasattr(maxtext_utils, "_can_reuse_restored_state"):
  original_reuse = maxtext_utils._can_reuse_restored_state

  @functools.wraps(original_reuse)
  def reuse(*args, **kwargs):
    result = original_reuse(*args, **kwargs)
    event("restore_reuse_decision", reused=bool(result))
    if not result:
      raise RuntimeError("PR #6640 did not reuse the complete restored state")
    return result

  maxtext_utils._can_reuse_restored_state = reuse
  time_call(maxtext_utils, "_init_concrete_state", "concrete_initialization_called")

event(
    "runtime_source",
    pr_commit=os.environ.get("PR_COMMIT", "baseline"),
    maxtext_utils_sha256=hashlib.sha256(Path(maxtext_utils.__file__).read_bytes()).hexdigest(),
    cache_dir=os.environ["JAX_COMPILATION_CACHE_DIR"],
)

original_iteration = train.training_loop_iteration


@functools.wraps(original_iteration)
def training_loop_iteration(jax_device_state, python_vars, immutable_data, *args, **kwargs):
  """Time the resumed optimizer call through output readiness."""
  step = int(python_vars["step"])
  train_step = jax_device_state["p_train_step"]

  @functools.wraps(train_step)
  def synchronized_step(*step_args, **step_kwargs):
    start = time.perf_counter()
    event("training_step_start", step=step)
    result = train_step(*step_args, **step_kwargs)
    dispatched = time.perf_counter()
    jax.block_until_ready(result)
    ready = time.perf_counter()
    event("training_step_host_dispatch", start, ended=dispatched, step=step)
    event("training_step_wait_on_gpu", dispatched, ended=ready, step=step)
    event("training_step_ready", start, ended=ready, step=step, elapsed_since_launch=time.time() - START_EPOCH)
    scalar = result[1]["scalar"]
    event(
        "resumed_scalar_metrics",
        step=step,
        metrics={name: float(value) for name, value in scalar.items() if value.size == 1},
    )
    return result

  jax_device_state["p_train_step"] = synchronized_step
  try:
    return original_iteration(jax_device_state, python_vars, immutable_data, *args, **kwargs)
  finally:
    jax_device_state["p_train_step"] = train_step


train.training_loop_iteration = training_loop_iteration

config_glob = [
    Path(maxtext_globals.MAXTEXT_PKG_DIR) / "configs" / "base.yml"
    if hasattr(maxtext_globals, "MAXTEXT_PKG_DIR")
    else Path(train.__file__).resolve().parents[2] / "configs" / "base.yml",
    Path(train.__file__).resolve().parents[2] / "configs" / "base.yml",
]
config_path = next(path for path in config_glob if path.is_file())
maxtext_args = [
    "restart_benchmark",
    str(config_path),
    "model_name=deepseek3-671b",
    "hardware=gpu",
    "dataset_type=synthetic",
    "base_output_directory=/benchmark",
    f"run_name=output-{PHASE}",
    "load_full_state_path=/source/2",
    f"jax_cache_dir={os.environ["JAX_COMPILATION_CACHE_DIR"]}",
    "enable_checkpointing=true",
    "async_checkpointing=true",
    "save_checkpoint_on_start=false",
    "save_checkpoint_on_completion=false",
    "checkpoint_period=1000",
    "enable_goodput_recording=false",
    "monitor_goodput=false",
    "enable_tensorboard=false",
    "opt_type=adamw",
    "weight_dtype=bfloat16",
    "grad_dtype=bfloat16",
    "megablox=false",
    "sparse_matmul=true",
    "te_moe_block=false",
    "n_routing_groups=8",
    "topk_routing_group=4",
    "mu_dtype=bfloat16",
    "max_target_length=128",
    "per_device_batch_size=1",
    "attention=dot_product",
    "ici_data_parallelism=1",
    f"ici_fsdp_parallelism={int(os.environ["NNODES"]) * 4}",
    "dcn_data_parallelism=1",
    "dcn_fsdp_parallelism=1",
    "learning_rate_schedule_steps=6",
    "steps=4",
]
event("maxtext_main_start", args=maxtext_args)
train.main(maxtext_args)
event("maxtext_main_done")
