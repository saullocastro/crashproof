#!/bin/bash
#SBATCH --job-name=cpfc_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/%u/cp_fused_composite_runs/%x_%j.out
# compiled layered composite shells on CUDA: fused vs torch (shell cases with layered sections,
# SANDWTHICK2, composite crash tube), ms per increment torch / fused / full on the composite tube
# (30k shells) and, as a regression, on the J2 tube.
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_composite TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_fused_composite
R=/scratch/$USER/cp_fused_composite_runs
T=/scratch/$USER/fex_runs/tube141
D=tests/data/radioss
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_shell import _ext; _ext(torch.device('cuda')); _ext(torch.device('cpu')); print('built in %.0f s' % (time.time()-t))"
echo "== layered shell cases, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_composite.py --device cuda --n 400
echo "== SANDWTHICK2 on CUDA $(date)"
python verif/crash/fused/check_composite_decks.py $D/SANDWTHICK2_0000.rad $D/SANDWTHICK2_0001.rad --n 0 --every 1 --device cuda
echo "== composite tube on CUDA, 1500 increments $(date)"
python verif/crash/fused/check_composite_decks.py $R/ctube_0000.rad $R/ctube_0001.rad --n 1500 --every 50 --device cuda
echo "== composite tube on CUDA, 300 increments, v0 2 $(date)"
python verif/crash/fused/check_composite_decks.py $R/ctube_0000.rad $R/ctube_0001.rad --n 300 --v0 2 --device cuda
echo "== composite tube: time per increment $(date)"
python verif/crash/fused/check_tube.py $R/ctube_0000.rad $R/ctube_0001.rad --mode time --which all --device cuda --n 300 --warm 20
echo "== composite tube: profiles $(date)"
python verif/crash/fused/check_tube.py $R/ctube_0000.rad $R/ctube_0001.rad --mode profile --kind full --device cuda --n 200
python verif/crash/fused/check_tube.py $R/ctube_0000.rad $R/ctube_0001.rad --mode profile --kind torch --device cuda --n 50
echo "== J2 tube (regression): time per increment $(date)"
python verif/crash/fused/check_tube.py $T/tube_crash_0000.rad $T/tube_crash_0001.rad --mode time --which all --device cuda --n 300 --warm 20
echo "== done $(date)"
