#!/bin/bash
#SBATCH --job-name=cpdt_sigterm
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/cp_ply_dtcollapse_runs/%x_%j.out
# scancel test of a run folder (sigterm_test.py); same launch as plydamage_gpu.slurm (python in the
# foreground of the batch shell). The bash trap only shows when the shell itself got SIGTERM.
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_ply_dtcollapse TORCH_CUDA_ARCH_LIST=8.0
trap 'echo "[$(date +%T)] batch shell got SIGTERM"' TERM
cd /scratch/$USER/cp_ply_dtcollapse
R=/scratch/$USER/cp_ply_dtcollapse_runs
echo "[$(date +%T)] start, shell pid $$"
# LAUNCH="" (python in the foreground of the batch shell, as plydamage_gpu.slurm) or "srun" (a job step)
${LAUNCH} python verif/crash/plydt/sigterm_test.py $R/ctube_0000.rad $R/ctube_0001.rad --out $R/sigterm_run${LAUNCH:+_$LAUNCH}
echo "[$(date +%T)] python exit status $?"
