#!/bin/bash
#SBATCH --job-name=cpfsol_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/cp_fused_solid_runs/%x_%j.out
# compiled solid blocks (Hex8R, TShell8, Tet4, Cohesive8) on CUDA: fused vs torch on all cases of
# check_solid.py (reproducible sums on), one increment from the same state on a few
# multi-element cases, the CUDA tests of tests/test_fused_solid.py, then the time per increment
# of the bonded plates (torch, compiled, compiled in the device-time mode).
# STAGE: cases, onestep, tests, time (default all).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_solid TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_fused_solid
STAGE=${STAGE:-cases,onestep,tests,time}
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_solid import _ext; _ext(torch.device('cuda')); print('built in %.0f s' % (time.time()-t))"
if [[ $STAGE == *cases* ]]; then
echo "== cases, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_solid.py --device cuda --det --n ${NSTEP:-3000} $CASES
fi
if [[ $STAGE == *onestep* ]]; then
echo "== one increment from the same state on CUDA $(date)"
python verif/crash/fused/check_solid.py --device cuda --det --onestep --n 3000 cant_jc cant_jchypo tsc_jc tcant_jc dcb_el dcb_jc_phys plate
fi
if [[ $STAGE == *tests* ]]; then
echo "== CUDA tests $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_solid.py -k cuda
fi
if [[ $STAGE == *time* ]]; then
for n in ${NEL:-60 100}; do
echo "== timing, bonded plates n=$n $(date)"
python verif/crash/fused/check_solid.py --timing --device cuda --n_el $n --steps ${STEPS:-300}
done
fi
echo "== done $(date)"
