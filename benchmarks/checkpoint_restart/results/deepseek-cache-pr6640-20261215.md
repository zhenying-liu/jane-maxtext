# Restore and restart timing summary

All durations are seconds. **Available/Empty name the JAX executable cache**, not the Lustre cache. Both use fresh Python processes. Available avoids recompiling matching executables; Empty includes that cost. Filesystem and CUDA cache states are uncontrolled unless separately recorded.

**Numerical qualification:** the 32-GPU baseline and PR resumed losses differ by 0.000740528; the difference repeats across executable-cache conditions. All recorded losses are finite. A separate untimed 32-GPU diagnostic compared SHA-256 hashes of every local state shard and every training-input shard on all eight ranks: baseline and PR values were byte-identical before the update. Both timed arms used the same training-executable cache key. The resulting scalar loss is still not bitwise equal; its runtime numerical cause has not been isolated. Full next-state equality is not established. Timing completion does not establish numerical equivalence or a statistically validated PR speedup.

## 1. Restore time breakdown

| Test / cache or diagnostic | Before reads | Read/placement window | After reads | Restore-ready total | Separate H2D diagnostic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical baseline / 32 GPUs / cache available | 0.038 | 29.759 | 0.778 | 30.574 | — |
| Historical baseline / 32 GPUs / cache empty | 0.055 | 35.439 | 0.721 | 36.215 | — |
| Historical baseline / 64 GPUs / cache available | 0.042 | 11.892 | 0.230 | 12.163 | — |
| Historical baseline / 64 GPUs / cache empty | 0.056 | 11.299 | 0.239 | 11.595 | — |
| DeepSeek-V3 671B / 32 GPUs / baseline / cache empty | 0.052 | 31.966 | 8.852 | 40.870 | — |
| DeepSeek-V3 671B / 32 GPUs / baseline / cache available | 0.039 | 36.594 | 0.494 | 37.127 | — |
| DeepSeek-V3 671B / 32 GPUs / pr6640 / cache empty | 0.046 | 34.653 | 0.501 | 35.199 | — |
| DeepSeek-V3 671B / 32 GPUs / pr6640 / cache available | 0.037 | 34.400 | 0.400 | 34.837 | — |
| DeepSeek-V3 671B / 64 GPUs / baseline / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 64 GPUs / baseline / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 64 GPUs / pr6640 / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 64 GPUs / pr6640 / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / baseline / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / baseline / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / pr6640 / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / pr6640 / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — |

Native rows end at GPU readiness. CPU-target diagnostic rows end at pinned-host readiness; their final column is a separate synchronized H2D measurement, maximized independently across ranks. It is not part of native restore and must not be added to native totals. The central window includes overlapping reads, decode, host work and placement; it is not exclusive disk time.

## 2. Full restart time breakdown

| Test / executable cache | Launch/imports | Init/coordination | Restore | Other setup | Executable prep | First update | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical baseline / 32 GPUs / cache available | 4.416 | 5.863 | 30.574 | 4.144 | 1.035 | 18.931 | 0.008 | 64.970 |
| Historical baseline / 32 GPUs / cache empty | 6.504 | 3.671 | 35.673 | 8.515 | 5.751 | 18.714 | 0.026 | 78.854 |
| Historical baseline / 64 GPUs / cache available | 4.430 | 9.231 | 12.033 | 3.395 | 1.049 | 36.156 | 0.008 | 66.303 |
| Historical baseline / 64 GPUs / cache empty | 4.421 | 7.806 | 11.500 | 7.149 | 5.524 | 36.705 | 0.026 | 73.132 |
| DeepSeek-V3 671B / 32 GPUs / baseline / cache empty | 6.463 | 4.466 | 40.811 | 7.685 | 6.120 | 20.129 | 0.026 | 85.699 |
| DeepSeek-V3 671B / 32 GPUs / baseline / cache available | 6.505 | 4.307 | 36.861 | 3.894 | 1.041 | 20.399 | 0.008 | 73.015 |
| DeepSeek-V3 671B / 32 GPUs / pr6640 / cache empty | 6.511 | 4.715 | 35.199 | 3.021 | 5.687 | 19.646 | 0.023 | 74.802 |
| DeepSeek-V3 671B / 32 GPUs / pr6640 / cache available | 6.540 | 5.094 | 34.837 | 2.686 | 0.996 | 19.687 | 0.008 | 69.847 |
| DeepSeek-V3 671B / 64 GPUs / baseline / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 64 GPUs / baseline / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 64 GPUs / pr6640 / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 64 GPUs / pr6640 / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / baseline / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / baseline / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / pr6640 / cache empty — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |
| DeepSeek-V3 671B / 128 GPUs / pr6640 / cache available — INCOMPLETE / NOT MEASURED | — | — | — | — | — | — | — | — |

Each restore row uses its slowest restore rank; each restart row uses its slowest full-restart rank. These may differ, so their restore cells need not match. Restart cells are additive on that same rank (minor rounding differences remain). Restart starts before Python imports and ends at the first completed resumed update; scheduler/container startup is excluded. Missing or failed measurements are not zero.


## Largest measured windows

DeepSeek-V3 671B / 32 GPUs / baseline: restore windows rank read/decode/placement window (36.594 s), after reads (0.494 s), before reads (0.039 s). Largest additive restart phases are native restore (36.861 s), first update (20.399 s), launch/imports (6.505 s).

DeepSeek-V3 671B / 32 GPUs / pr6640: restore windows rank read/decode/placement window (34.400 s), after reads (0.400 s), before reads (0.037 s). Largest additive restart phases are native restore (34.837 s), first update (19.687 s), launch/imports (6.540 s).

These rankings describe measured windows; disk/decode/DMA are not separately attributable from this trace.

## Coverage and experiment identity

The prior document validates DeepSeek-V3 671B on **32 and 64 GPUs**. It does not validate DeepSeek on 4 or 16 GPUs. The prior 128-GPU job 313911 failed before checkpoint save. A separate 4-GPU startup probe passed; it was not a full DeepSeek benchmark. 

These are the full 61-layer `deepseek3-671b` architecture with random weights and synthetic data, not pretrained DeepSeek-V3.1 loading. BF16 weights, gradients and AdamW moments, sequence length 128, batch 1 per GPU, one FSDP replica. Global batch changes with GPU count. The model weights plus Adam moments occupy about 3.66 TiB logically, before gradients and temporary buffers. The historical checkpoint index is 2, committed after update 3; updates 4–5 then completed without replacing it. Every new restart must restore index 2 and complete update 4 (loop index 3).

Both new arms use the MaxText `jax_cache_dir` option. The PR arm applies exactly the [PR #6640](https://github.com/AI-Hypercomputer/maxtext/pull/6640) patch at `e3c7e9e4f23e3f596dbc0e20df42446fb248192f` to the pinned container source. A reuse decision is required on every rank. Checkpoints remain read-only; explicit loading uses a separate writable output manager. Native restore timing observes `ocp.load` through readiness; historical manager loading used `load_checkpointables`. Compare new baseline and PR arms with each other; historical figures are context.

The pinned image is `ghcr.io/nvidia/jax@sha256:c2cd17074f0967229137d9b26305e76dc2127b2f47a270ba4d7998b7ff9b9c53`. All new runs use the historical `platform` allocator, disabled GPU preallocation and 0.98 memory fraction. Pinned-host ceiling is 1024 GiB with preallocation disabled. The ceiling is not allocated memory. Per-rank GPU headroom and host memory, per-phase source hashes, effective arguments, container launch epochs and scheduler allocation are retained with the experiment.

32/64 GPUs reuse their respective retained checkpoints; 128 GPUs reshards the retained 64-GPU checkpoint. A fresh native 128-GPU save is outside these new restore comparisons. Each topology must pass a synchronized RNG/local-JIT/global-reduction probe first.

## Scheduler state

Collected 2026-12-16 04:46:51 UTC. Pending jobs have no new timings.

| Job | Work | State | Exit | Elapsed |
| --- | --- | --- | --- | --- |
| 340815 | PR CPU tests | COMPLETED | 0:0 | 00:01:32 |
| 340835 | Explicit-load smoke + PR GPU tests | COMPLETED | 0:0 | 00:01:48 |
| 340838 | 32-GPU comparison | COMPLETED | 0:0 | 00:08:07 |
| 340839 | 64-GPU comparison | PENDING | 0:0 | 00:00:00 |
| 340840 | 128-GPU comparison | PENDING | 0:0 | 00:00:00 |
| 340849 | Short 128-GPU execution probe | PENDING | 0:0 | 00:00:00 |
| 340908 | Tiny four-GPU timing harness | COMPLETED | 0:0 | 00:02:16 |
| 341013 | Untimed 32-GPU state/input SHA-256 diagnostic | COMPLETED | 0:0 | 00:06:05 |

## Validation and limitations

Pinned-image CPU tests: **12 passed, 3 skipped**, with 11 subtests. GPU tests: **15 passed**, with 11 subtests. A tiny explicit full-state restore into a separate writable manager matched all saved leaves exactly and skipped concrete initialization. This validates the small restore flow, not completion of the full 671B campaign. The tiny four-GPU training harness also completed all four restart phases: cache labels and additive sums validated, both PR phases skipped concrete initialization, and baseline/PR scalar metrics matched exactly. The timing summarizer reproduced historical 32/64-GPU totals and rejected an incorrect topology.

No new PR speedup is claimed until all ranks complete the resumed update, executable-cache conditions match the labels, and Slurm exits are checked. Scalar loss comparisons complement the PR tests; they are not a full distributed state-equality proof. These are individual trials without confidence intervals. Filesystem/CUDA cache state is uncontrolled.

The historical 128-GPU model-free probe failed in all five modes at the first GPU operation with `Device id 0 is out of range [0, -1)`, including plain JAX without MaxText. This establishes a runtime/startup blocker in that attempt, not a checkpoint or model capacity limit.

See [machine-readable evidence](deepseek-cache-pr6640-20261215.json) for per-rank timing validation, compact runtime evidence and scalar-loss comparisons. The complete native JSONL timelines, original/effective runtime source, Slurm logs, phase exits, host/GPU memory records and source checkpoint paths are retained in the local experiment directory `deepseek-cache-pr6640-20261215`. Jobs 340807/340809/340811 were cancelled while pending, before execution, when replaced by 340838/340839/340840 to isolate phase failures.
