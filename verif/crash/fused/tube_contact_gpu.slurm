#!/bin/bash
#SBATCH --job-name=fex_contact
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# compiled TYPE25 contact on the GPU: the contact cases fused vs torch (CUDA), then Tom's 1.41 mm
# tube: ms per increment torch / fused shells / fused shells + fused contact ("full"), agreement
# of the compiled contact with the torch one (fused,full) against the run-to-run scatter of the
# torch contact (fused,fused) and of the compiled one (full,full), and the profile of the full run.
# SRC: copy of the repository (default /scratch/$USER/fextorch_contact); N increments (1000)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-/scratch/$USER/fex_build_contact} TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd ${SRC:-/scratch/$USER/fextorch_contact}
D=/scratch/$USER/fex_runs/tube141
N=${N:-1000}
T="python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --device cuda"
echo "== build $(date)"
python -c "
import torch, time
from crashproof.explicit import fused_shell, fused_contact
for m in (fused_contact, fused_shell):
    for d in ('cuda', 'cpu'):
        t = time.time(); m._ext(torch.device(d)); print(m.__name__, d, 'built in %.0f s' % (time.time() - t), flush=True)
"
echo "== contact cases, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_contact_cases.py --device cuda --repeat
echo "== tube: time per increment $(date)"
$T --mode time --which ${WHICH:-all} --n $N --warm 20
echo "== tube: profile of the full run $(date)"
$T --mode profile --kind full --n $N --warm 0
echo "== tube: fused,full (torch contact vs compiled contact) $(date)"
$T --mode compare --pair fused,full --n $N
echo "== tube: full,full $(date)"
$T --mode compare --pair full,full --n $N
echo "== tube: fused,fused (scatter of the torch contact) $(date)"
$T --mode compare --pair fused,fused --n $N
echo "== done $(date)"
