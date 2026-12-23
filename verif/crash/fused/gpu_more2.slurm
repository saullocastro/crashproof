#!/bin/bash
#SBATCH --job-name=g2_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/%u/cp_gpu_more2_runs/%x_%j.out
# cp_gpu_more2 on CUDA. STAGE (comma list, default tie,mixed,plate):
#   tiechk check_tied.py on CUDA only
#   tie    CUDA tests of the compiled tie, check_tied.py on CUDA, earlier rigid/contact-mass CUDA tests
#   mixed  time per increment of the mixed model (time_mixed.py), scales 1 and 2
#   plate  plate benchmark (check_solid.py --timing) with MAXSVS current and 4 (variant tree)
#   solid  CUDA tests of the compiled solids (failure criteria, hyperelastic) and their check scripts
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TORCH_CUDA_ARCH_LIST=8.0
export FEX_BUILD_DIR=/scratch/$USER/build_cp_gpu_more2
nvidia-smi -L
cd /scratch/$USER/cp_gpu_more2
STAGE=${STAGE:-tie,mixed,plate}
echo "== build $(date)"
python -c "
import torch, time
t = time.time()
from crashproof.explicit import fused_shell, fused_solid, fused_contact, fused_rigid
for m in (fused_shell, fused_solid, fused_contact, fused_rigid):
    m._ext(torch.device('cuda'))
print('built in %.0f s' % (time.time() - t))"
if [[ ,$STAGE, == *,tie,* ]]; then
echo "== CUDA tests, tie $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_tied.py -k cuda -rs
python -m pytest -q -p no:cacheprovider tests/test_contact_masses_cuda.py tests/test_fused_rigid.py -k cuda -rs
echo "== check_tied on CUDA $(date)"
python verif/crash/fused/check_tied.py --device cuda
fi
if [[ $STAGE == *tiechk* ]]; then
echo "== check_tied on CUDA $(date)"
python verif/crash/fused/check_tied.py --device cuda
fi
if [[ $STAGE == *mixed* ]]; then
for sc in 1 2; do
echo "== mixed model scale $sc $(date)"
python verif/crash/fused/time_mixed.py --device cuda --scale $sc --steps 100 --warm 50
done
fi
if [[ $STAGE == *plate* ]]; then
for n in 60 100; do
echo "== plate n=$n MAXSVS current $(date)"
python verif/crash/fused/check_solid.py --timing --n_el $n --steps 200 --device cuda
echo "== plate n=$n MAXSVS 4 (variant) $(date)"
(cd /scratch/$USER/cp_gpu_more2_svs4 && FEX_BUILD_DIR=/scratch/$USER/build_cp_gpu_more2_svs4 \
  python verif/crash/fused/check_solid.py --timing --n_el $n --steps 200 --device cuda)
done
fi
if [[ $STAGE == *solid* ]]; then
echo "== CUDA tests, compiled solids $(date)"
python -m pytest -q -p no:cacheprovider $(ls tests/test_fused_solid.py tests/test_fused_fail.py tests/test_fused_hyper.py 2>/dev/null) -k cuda -rs
for s in check_fail.py check_hyper.py; do
[ -f verif/crash/fused/$s ] && { echo "== $s on CUDA $(date)"; python verif/crash/fused/$s --device cuda --det; }
done
fi
echo "== done $(date)"
