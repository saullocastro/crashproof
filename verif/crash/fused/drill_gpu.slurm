#!/bin/bash
#SBATCH --job-name=fex_drill
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# compiled QEPH block with the drilling rotations of Zhu and Zacharia (drilling_model='zhu') on
# the GPU: fused (CUDA) against torch (CUDA) on the drill variants and the base shell cases.
# SRC: copy of the repository (default /scratch/$USER/fextorch_drill)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/fex_build_drill TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
SRC=${SRC:-/scratch/$USER/fextorch_drill}
cd $SRC
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_shell import _ext; _ext(torch.device('cuda')); print('built in %.0f s' % (time.time()-t))"
echo "== drill variants and shell cases, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_cases.py qal_plate_impulse+zhu qal_plate_impulse+erosion+zhu q_bend_warp1+zhu \
    q_free_hourglass_wz+zhu q_free_hourglass_dist_wz+zhu q_free_hourglass_warp_wz+zhu q_free_hourglass_warp_wz+zhu_k1 \
    qal_plate_impulse+zhu_radioss q_free_hourglass_dist_wz+zhu_radioss q_free_hourglass_warp_wz+drill \
    --variants --device cuda --n 400
python verif/crash/fused/check_cases.py q_plate_impulse q_bend_warp1 q_free_hourglass_warp qal_plate_impulse_dist \
    qal_tube --device cuda --n 400
echo "== done $(date)"
