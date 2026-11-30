#!/bin/bash
# Up to 4 independent one-GPU runs on one GH200 node, one per GPU, each pinned to the CPU cores of its own Grace:
#   sbatch --account=<project> --time=20:00:00 --job-name=<name> --output=$SLURM_LOG_DIR/%x-%j.out \
#       scripts/slurm/run_pack.sbatch <spec file>
# <spec file>: one run per line, "<run name> <entry point> <args...>" (args without spaces), e.g.
#   lit_e2b_it_full280_mse_mx0.0_lr0.001_L8_D384_x1-none_s0 run_distill.py +experiment=lit/base student.num_hidden_layers=8 student.hidden_size=384 seed=0
# scripts/slurm/submit_shrink_study.sh writes them. Why not one run over the 4 GPUs (DDP): with the 16 x 768 student,
# DDP gave 9.8 images/s per GPU on average (4.2-18, erratic) against a steady 18.4 for one GPU, so four one-GPU runs
# get ~2x the node's throughput. Each run logs to $SLURM_LOG_DIR/<run name>-<job id>.out; the job fails if any run fails.
#SBATCH --job-name=ovlm-pack
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4
#SBATCH --time=24:00:00
set -uo pipefail
ROOT="${ONBOARD_VLM_ROOT:-/capstor/scratch/cscs/${USER:-$(id -un)}/onboardvlm}"
CODE="${ONBOARD_VLM_CODE:-$HOME/repos/onboardVLM}"
if [ -z "${CONDA_BASE:-}" ] && [ -n "${CONDA_EXE:-}" ]; then CONDA_BASE="$(cd "$(dirname "$CONDA_EXE")/.." && pwd)"; fi
CONDA_BASE="${CONDA_BASE:-$ROOT/miniforge3}"
[ -f "$CONDA_BASE/etc/profile.d/conda.sh" ] || { echo "no conda at $CONDA_BASE: export CONDA_BASE=\$(conda info --base) before submitting" >&2; exit 1; }
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "${ONBOARD_VLM_ENV:-onboardvlm}"
cd "$CODE"
source scripts/paths.sh
SPEC="${1:?usage: run_pack.sbatch <spec file>}"
[ -f "$SPEC" ] || { echo "no spec file $SPEC" >&2; exit 2; }
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" CUDA_DEVICE_ORDER=PCI_BUS_ID
NG=$(nvidia-smi -L 2>/dev/null | wc -l)
echo "job ${SLURM_JOB_ID:-?} on $(hostname): $(grep -c . "$SPEC") run(s) from $SPEC on $NG GPUs | commit $(git rev-parse --short HEAD 2>/dev/null || echo ?)"
cpus_of() {  # the CPUs next to GPU $1 (its Grace), from the device's sysfs entry; empty if unknown
  local bus
  bus="$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$1" 2>/dev/null | tr 'A-F' 'a-f' | tr -d ' ')"
  [ -n "$bus" ] && cat "/sys/bus/pci/devices/${bus: -12}/local_cpulist" 2>/dev/null || true
}
i=0; pids=(); names=()
while read -r name entry rest; do
  [ -n "$name" ] || continue
  [ "$i" -lt "$NG" ] || { echo "more runs than GPUs in $SPEC" >&2; break; }
  read -r -a args <<< "$rest"
  cpus="$(cpus_of "$i")"
  log="${SLURM_LOG_DIR:-.}/${name}-${SLURM_JOB_ID:-local}.out"
  echo "  GPU $i (CPUs ${cpus:-any}): $name -> $log"
  (
    export CUDA_VISIBLE_DEVICES="$i" OMP_NUM_THREADS=16
    if [ -n "$cpus" ] && command -v taskset >/dev/null; then exec taskset -c "$cpus" python -u "$entry" "${args[@]}"; fi
    exec python -u "$entry" "${args[@]}"
  ) > "$log" 2>&1 &
  pids+=("$!"); names+=("$name"); i=$((i + 1))
done < "$SPEC"
fail=0
for k in "${!pids[@]}"; do
  wait "${pids[$k]}"; rc=$?
  if [ "$rc" -eq 0 ]; then echo "  done   ${names[$k]}"; else echo "  FAILED ${names[$k]} (exit $rc): see its log"; fail=1; fi
done
exit "$fail"
