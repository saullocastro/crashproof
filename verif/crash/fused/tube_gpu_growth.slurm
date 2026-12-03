#!/bin/bash
#SBATCH --job-name=fex_shell_growth
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# Tom's 1.41 mm tube on the GPU: growth of the difference torch/fused against the run-to-run
# scatter of torch and of fused on CUDA, and the time inside the contact (after tube_gpu.slurm,
# which builds the extension in FEX_BUILD_DIR)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/fex_build_shell TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd ${SRC:-/scratch/$USER/fextorch_shell}
D=/scratch/$USER/fex_runs/tube141
T="python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --device cuda"
echo "== fused,fused $(date)"; $T --mode compare --pair fused,fused --n 1000
echo "== torch,torch $(date)"; $T --mode compare --pair torch,torch --n 1000
echo "== torch,fused $(date)"; $T --mode compare --pair torch,fused --n 1000
echo "== fused profile with contact breakdown $(date)"; $T --mode profile --fused --n 200
echo "== done $(date)"
