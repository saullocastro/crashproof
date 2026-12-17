#!/bin/bash
#SBATCH --job-name=fex_shell
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# compiled shell blocks on the GPU: shell cases fused vs torch (CUDA), then Tom's 1.41 mm tube
# (OpenRadioss deck, /AMS removed): ms per increment torch vs fused, agreement, profiles.
# SRC: copy of the repository (default /scratch/$USER/fextorch_shell)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/fex_build_shell TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
SRC=${SRC:-/scratch/$USER/fextorch_shell}
cd $SRC
D=/scratch/$USER/fex_runs/tube141
N=${N:-1000}
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_shell import _ext; _ext(torch.device('cuda')); _ext(torch.device('cpu')); print('built in %.0f s' % (time.time()-t))"
echo "== shell cases, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_cases.py q_plate_impulse q_bend_warp1 q_free_hourglass_warp qal_strip qal_plate_impulse_dist \
    al_plate_impulse_dist plate_impulse bend_warp4 qal_tube al_tube --device cuda --n 400
echo "== tube: time per increment $(date)"
python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --mode time --device cuda --n $N --warm 20
echo "== tube: fused vs torch, $N increments $(date)"
python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --mode compare --device cuda --n $N
echo "== tube: profiles $(date)"
python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --mode profile --fused --device cuda --n 300
python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --mode profile --device cuda --n 100
echo "== done $(date)"
