#!/bin/bash
#SBATCH --job-name=fex_ndt
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# Tom's 1.41 mm tube (OpenRadioss deck), 2 ms, compiled shells + compiled TYPE25 contact, against
# OpenRadioss T01, for the variants of RUNS (space-separated):
#   ndt   nodal time step with contact interfaces (default of model_from_radioss)
#   eldt  element time step only (--dt element, the time step of the runs before the nodal one)
#   conv  nodal time step, converged return map of Iplas 1 (--converged)
#   nodrill  nodal time step, Idrill 1 not applied (--drilling off: free drilling rotations)
# SRC: copy of the repository (default /scratch/$USER/fextorch_contact)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-/scratch/$USER/fex_build_contact} TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
SRC=${SRC:-/scratch/$USER/fextorch_contact}
cat $SRC/HEAD_COMMIT 2>/dev/null
D=/scratch/$USER/fex_runs/tube141
OUT=/scratch/$USER/fex_runs/tube141_ndt
mkdir -p $OUT
for v in ${RUNS:-ndt eldt conv}; do
    case $v in
        ndt) opt="";;
        eldt) opt="--dt element";;
        conv) opt="--converged";;
        nodrill) opt="--drilling off";;
    esac
    echo "== $v ($opt) $(date)"
    python $SRC/verif/crash/run_rad.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad -o $OUT/tube_${v}_${SLURM_JOB_ID}.csv \
        --device cuda --no-strict --fused full $opt --t-end ${TEND:-2.0} --progress 2000 \
        --compare $D/tube_crashT01.csv 2>&1 | grep -v -i warn
done
echo "== done $(date)"
