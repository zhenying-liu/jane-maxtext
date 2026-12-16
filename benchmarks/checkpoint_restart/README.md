# DeepSeek checkpoint restart comparison

This Rhea benchmark compares the pinned MaxText container with the exact change
from [PR #6640](https://github.com/AI-Hypercomputer/maxtext/pull/6640), commit
`e3c7e9e4f23e3f596dbc0e20df42446fb248192f`. It uses `deepseek3-671b`, the
61-layer DeepSeek-V3 architecture with synthetic inputs and randomly initialized
weights. It does not load pretrained DeepSeek-V3.1 weights.

The retained checkpoints were committed after update 3 (checkpoint index 2),
followed by updates 4 and 5 without replacing the checkpoint. Each new process
loads checkpoint 2 and completes update 4. Model weights, gradients and AdamW
moments are BF16; sequence length is 128 and batch size is 1 per GPU. There is one
FSDP model replica across all GPUs, four GPUs per process and one process per node.
Changing GPU count changes global batch size. The 128-GPU attempt reshards the
64-GPU checkpoint; it is not a native 128-GPU save benchmark.

## Run

Generate the reviewed patch rather than introducing another implementation:

```bash
git fetch origin refs/pull/6640/head:refs/remotes/origin/pr-6640
test "$(git rev-parse origin/pr-6640)" = e3c7e9e4f23e3f596dbc0e20df42446fb248192f
git diff origin/pr-6640^ origin/pr-6640 -- src/maxtext/utils/maxtext_utils.py > benchmarks/checkpoint_restart/pr6640.patch
export HARNESS_DIR="$PWD/benchmarks/checkpoint_restart"
export SOURCE_CHECKPOINT=/path/to/retained/training/checkpoints
mkdir /path/to/new-attempt
cd /path/to/new-attempt
sbatch --nodes=16 --output=slurm-%j.log "$HARNESS_DIR/submit.sbatch"
```

Use 8, 16 or 32 nodes for 32, 64 or 128 GPUs. Each attempt directory must be new.
The pinned image and baseline source hash are checked before applying the patch;
patch application rejects fuzzy matches. Original and effective source are saved
for every rank. Historical checkpoint data is mounted read-only at `/source`.
MaxText gets a writable, experiment-owned output manager for each phase and
`load_full_state_path=/source/2`. A small RNG/local-JIT/global-reduction probe must
succeed on every rank before checkpoint loading begins.

The `platform` allocator, disabled GPU preallocation and 0.98 memory fraction
match the completed historical DeepSeek runs. The pinned-host allocator has a
1024 GiB ceiling with preallocation disabled; this is not a reservation. Check
current host/GPU headroom before changing model size or topology.

## Cache and measurements

Both arms use the existing MaxText `jax_cache_dir` option. Each arm first uses an
empty, experiment-owned directory, then reuses that directory in a fresh process.
Every rank must report a miss/hit for `jit_train_step-` in the corresponding
phase. The main comparison uses the available-cache phase. Lustre/client and CUDA
cache states are uncontrolled, and no shared cache is cleared.

Restore begins at the native Orbax load call and ends after restored-array
readiness. Its additive windows are entry to first shard read, first read to last
read completion, and last read to array readiness. Read/decode/placement overlap;
these windows do not separately measure physical disk, decode or DMA latency.
Explicit loading uses `ocp.load` rather than the historical manager's
`load_checkpointables`; compare the new arms with each other. Old numbers are
context, not a controlled comparison of the PR.

Restart begins before Python imports and ends at the first completed resumed
optimizer update. Additive phases use the same slowest end-to-end rank: launch
and imports, initialization and coordination, restore, other setup, executable
preparation, first update, and residual orchestration. Container startup is
recorded separately and scheduler wait is excluded. Detailed cache timers and
host submission timers are nested; do not add them to the total.

PR phases must report a successful complete-restore reuse decision. Any fallback
raises an error; any concrete initialization call is recorded. Resumed scalar
metrics are recorded after the timing endpoint for correctness comparisons.
A successful probe or restore alone is not a successful restart. Check terminal
Slurm state and every rank's completion event before using any timing.
