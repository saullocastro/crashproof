#!/bin/bash
#SBATCH --job-name=g3_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/%u/cp_gpu_more3_runs/%x_%j.out
# cp_gpu_more3 on CUDA. STAGE (comma list):
#   prof   where the CUDA-graph increment time goes (profile_graph.py, scales 1 and 2)
#   mixed  time per increment of the mixed model (time_mixed.py), scales 1 and 2
#   mixedlong  scale 2 timed after 150 increments (past the contact-buffer growth and recapture at 140)
#   solid  CUDA tests of the compiled solids and shells (incl. Mullins m = 0, FLD) and their check scripts
#   tests  CUDA tests of graphs, rigid, contact masses, ties
#   buildcmp  time the CUDA build of the solid module from scratch, old tree (64afd9c) and this one
#   bitcuda   compiled solids on CUDA, old module against new, bitwise (bitwise_solid.py --device cuda)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TORCH_CUDA_ARCH_LIST=8.0
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-/scratch/$USER/build_cp_gpu_more3}
nvidia-smi -L
cd ${TREE:-/scratch/$USER/cp_gpu_more3}
git log --oneline -1
STAGE=${STAGE:-prof}
BASE=/scratch/$USER/cp_gpu_more3_base       # the tree of 64afd9c (before this branch)
if [[ ,$STAGE, == *,buildcmp,* ]]; then
for t in $BASE $PWD; do
echo "== solid CUDA build from scratch, $t ($(nproc) CPUs) $(date)"
rm -rf /scratch/$USER/build_cp_gpu_more3_cmp
(cd $t && FEX_BUILD_DIR=/scratch/$USER/build_cp_gpu_more3_cmp python -c "
import torch, time
from crashproof.explicit import fused_solid
t = time.time(); fused_solid._ext(torch.device('cuda')); print('solid CUDA module built in %.0f s' % (time.time() - t))")
done
fi
echo "== build $(date)"
python -c "
import torch, time
from crashproof.explicit import fused_shell, fused_solid, fused_contact, fused_rigid
for m in (fused_shell, fused_solid, fused_contact, fused_rigid):
    t = time.time()
    m._ext(torch.device('cuda'))
    print(m.__name__, 'built in %.0f s' % (time.time() - t), flush=True)"
if [[ ,$STAGE, == *,prof,* ]]; then
for sc in 2 1; do
echo "== profile scale $sc $(date)"
python verif/crash/fused/profile_graph.py --scale $sc --steps 100 --warm 50 --prof 20
done
fi
if [[ ,$STAGE, == *,mixed,* ]]; then
for sc in 1 2; do
echo "== mixed model scale $sc $(date)"
python verif/crash/fused/time_mixed.py --device cuda --scale $sc --steps 100 --warm 50
done
fi
if [[ ,$STAGE, == *,mixedlong,* ]]; then
echo "== mixed model scale 2, timed after 150 increments $(date)"
python verif/crash/fused/time_mixed.py --device cuda --scale 2 --steps 200 --warm 150
fi
if [[ ,$STAGE, == *,tests,* ]]; then
echo "== CUDA tests, graphs/rigid/tie $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_tied.py tests/test_fused_contact.py tests/test_contact_masses_cuda.py tests/test_fused_rigid.py -k cuda -rs
fi
if [[ ,$STAGE, == *,solid,* ]]; then
echo "== CUDA tests, compiled solids and shells $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_solid.py tests/test_fused_fail.py tests/test_fused_hyper.py tests/test_fused_shell*.py -k cuda -rs
fi
if [[ ,$STAGE, == *,bitcuda,* ]]; then
# compiled solids on CUDA: the old module (64afd9c) against the new one, every array bitwise
for t in $BASE $PWD; do
n=$(basename $t)
echo "== bitwise_solid on CUDA, $n $(date)"
(cd $t && FEX_BUILD_DIR=/scratch/$USER/build_$n python verif/crash/fused/bitwise_solid.py --device cuda --suites solid hyper fail --n 200 --out /scratch/$USER/cp_gpu_more3_runs/cuda_$n.npz | tail -2)
done
python verif/crash/fused/bitwise_solid.py --compare /scratch/$USER/cp_gpu_more3_runs/cuda_cp_gpu_more3_base.npz /scratch/$USER/cp_gpu_more3_runs/cuda_cp_gpu_more3.npz | tail -8
fi
echo "== done $(date)"
