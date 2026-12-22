#!/bin/bash
#SBATCH --job-name=cfm_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:30:00
#SBATCH --output=/scratch/%u/cp_fused_more_runs/%x_%j.out
# blocks compiled by cp_fused_more (Tet4 nodal pressure, Tet10M, Penta6; thermal J2 and
# FailureMaterial with DuctileDamage; Neo-Hooke and Mooney-Rivlin) on CUDA: fused vs torch (reproducible sums on) on the new
# cases of check_solid.py, one increment from the same state on the multi-element cases, the
# CUDA tests of tests/test_fused_solid.py, then the time per increment (time_more.py).
# STAGE: cases, onestep, tests, time (default all).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_more TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_fused_more
STAGE=${STAGE:-cases,onestep,tests,time}
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_solid import _ext; _ext(torch.device('cuda')); print('built in %.0f s' % (time.time()-t))"
NEW=$(python -c "
import sys; sys.path.insert(0, 'verif/crash/fused'); import check_solid as cs
p = ('tblk_', 't10', 'p6', 't1_nodal', 'tcant_nodal')
m = ('jcth', 'duc', 'shear', 'jcd', '_nh', '_mr')
print(' '.join(k for k in cs.CASES if k.startswith(p) or any(x in k for x in m)))")
if [[ $STAGE == *cases* ]]; then
echo "== cases, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_solid.py --device cuda --det --n ${NSTEP:-400} ${CASES:-$NEW}
fi
if [[ $STAGE == *onestep* ]]; then
echo "== one increment from the same state on CUDA $(date)"
python verif/crash/fused/check_solid.py --device cuda --det --onestep --n 400 tcant_nodal_jc t10cant_jc p6cant_jc t10cant_jc_corot_mean cant_duc tcant_duc cant_jcth cant_nh tcant_mr t10blk_nh tblk_nodal_mr
fi
if [[ $STAGE == *tests* ]]; then
echo "== CUDA tests $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_solid.py -k cuda
fi
if [[ $STAGE == *time* ]]; then
for sc in ${SCALES:-1 2}; do
echo "== timing scale $sc $(date)"
python verif/crash/fused/time_more.py --device cuda --scale $sc --steps ${STEPS:-200}
done
fi
echo "== done $(date)"
