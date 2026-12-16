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
"""Require actual distributed GPU execution before full checkpoint restore."""
import json
import os
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_default_prng_impl", "unsafe_rbg")
jax.config.update("jax_use_shardy_partitioner", True)
jax.config.update("jax_remove_size_one_mesh_axis_from_type", True)
rank = int(os.environ["NODE_RANK"])
nodes = int(os.environ["NNODES"])
jax.distributed.initialize(
    coordinator_address=f"{os.environ['JAX_COORDINATOR_IP']}:{os.environ['JAX_COORDINATOR_PORT']}",
    num_processes=nodes,
    process_id=rank,
    local_device_ids=[0, 1, 2, 3],
    initialization_timeout=120,
)
assert (jax.device_count(), jax.local_device_count(), jax.process_count()) == (nodes * 4, 4, nodes)
jax.block_until_ready(jax.random.PRNGKey(0))
for device in jax.local_devices():
  value = jax.device_put(np.int32(7), device)
  assert int(jax.block_until_ready(jax.jit(lambda x: x + 1)(value))) == 8
mesh = jax.sharding.Mesh(np.array(jax.devices()), ("devices",))
sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("devices"))
value = jax.make_array_from_callback(
    (nodes * 4,), sharding, lambda index: np.ones((index[0].stop - index[0].start,), np.float32)
)
assert float(jax.block_until_ready(jax.jit(jnp.sum)(value))) == nodes * 4
Path(f"/benchmark/events/probe.rank{rank}.json").write_text(
    json.dumps(
        {
            "passed": True,
            "devices": jax.device_count(),
            "processes": nodes,
            "local_devices": jax.local_device_count(),
            "jax": jax.__version__,
        }
    )
    + "\n",
    encoding="utf-8",
)
jax.distributed.shutdown()
