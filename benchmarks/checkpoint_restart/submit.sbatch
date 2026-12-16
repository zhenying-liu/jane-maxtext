#!/usr/bin/env bash
#SBATCH --job-name=coreai_dlcompiler_ci-deepseek-cache-pr6640
#SBATCH --account=coreai_dlcompiler_ci
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=176
#SBATCH --exclusive
#SBATCH --partition=batch,backfill
#SBATCH --time=00:30:00
#SBATCH --time-min=00:15:00
#SBATCH --no-requeue
set -euo pipefail
: "${HARNESS_DIR:?Set HARNESS_DIR to the benchmark source directory}"
: "${SOURCE_CHECKPOINT:?Set SOURCE_CHECKPOINT to the checkpoint-manager root}"
run_dir=$PWD
mkdir "$run_dir/events"
scontrol show job "$SLURM_JOB_ID" > "$run_dir/slurm-allocation.txt"
readarray -t nodes < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
export JAX_COORDINATOR_IP
JAX_COORDINATOR_IP=$(getent ahostsv4 "${nodes[0]}" | awk 'NR==1 {print $1}')
export NNODES=$SLURM_JOB_NUM_NODES RESTART_PORT_BASE=$((21000+SLURM_JOB_ID%10000))
finalize() {
  result=$?
  trap - EXIT
  python3 "$HARNESS_DIR/finalize.py" "$run_dir" "$result"
  exit "$result"
}
trap finalize EXIT
sha256sum "$HARNESS_DIR"/*.py "$HARNESS_DIR"/*.sh "$HARNESS_DIR"/*.sbatch "$HARNESS_DIR/pr6640.patch" > "$run_dir/harness-sha256.txt"
index=0
aggregate=0
for phase in probe baseline_cold baseline_warm pr6640_cold pr6640_warm; do
  export RUN_PHASE=$phase JAX_COORDINATOR_PORT=$((RESTART_PORT_BASE+index))
  date +%s.%N > "$run_dir/$phase.container-launch-epoch.txt"
  if srun --mpi=none --kill-on-bad-exit=1 --cpu-bind=none --cpus-per-task="$SLURM_CPUS_PER_TASK" \
    --container-writable \
    --container-image='ghcr.io#nvidia/jax@sha256:c2cd17074f0967229137d9b26305e76dc2127b2f47a270ba4d7998b7ff9b9c53' \
    --container-mounts="$run_dir:/benchmark,$HARNESS_DIR:/harness:ro,$SOURCE_CHECKPOINT:/source:ro" \
    --container-workdir=/benchmark --no-container-entrypoint --no-container-mount-home bash /harness/run_rank.sh; then
    phase_exit=0
  else
    phase_exit=$?
    aggregate=1
  fi
  printf '%s %s\n' "$phase" "$phase_exit" >> "$run_dir/phase-exit-codes.txt"
  if [[ "$phase" == probe && "$phase_exit" != 0 ]]; then exit "$phase_exit"; fi
  index=$((index+1))
done
exit "$aggregate"
