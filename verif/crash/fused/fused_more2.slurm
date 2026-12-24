#!/bin/bash
#SBATCH --job-name=fm2_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/cp_fused_more2_runs/%x_%j.out
# cp_fused_more2 on CUDA. STAGE (comma list):
#   tests  CUDA tests of the touched test files
#   time   shell coupon with failure, torch against compiled (time_shell_fail.py)
#   check  every second case of check_shell_fail.py against torch on the GPU, largest differences
#   bit    compiled shells and solids that compiled before, old module (BASE) against new, bitwise
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TORCH_CUDA_ARCH_LIST=8.0
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_more2
OUT=/scratch/$USER/cp_fused_more2_runs
BASE=/scratch/$USER/cp_fused_more2_base
STAGE=${STAGE:-tests,time}
nvidia-smi -L
cd /scratch/$USER/cp_fused_more2
git log --oneline -1
date
python -m crashproof.ext_build shell_cuda solid_cuda contact_cuda rigid_cuda
date
if [[ ,$STAGE, == *,tests,* ]]; then
python -m pytest -q -p no:cacheprovider tests/test_fused_shell_fail.py tests/test_fused_shell.py tests/test_restart_compiled.py tests/test_fused_fail.py -k cuda -rs
date
fi
if [[ ,$STAGE, == *,time,* ]]; then
for sc in 1.5 3; do python verif/crash/fused/time_shell_fail.py --device cuda --scale $sc --mat ftab3 duc; done
date
fi
if [[ ,$STAGE, == *,check,* ]]; then
for i in 0 2; do python verif/crash/fused/check_shell_fail.py --device cuda --part $i/4 > $OUT/shell_fail_cuda_$i.txt 2>&1 & done
wait
cat $OUT/shell_fail_cuda_[02].txt
date
fi
if [[ ,$STAGE, == *,bit,* ]]; then
for t in $BASE $PWD; do
MORE=$t/verif/crash/fused/bitwise_shell_more.py    # this tree's bitwise_shell.py, copied into both
cp $OUT/bitwise_shell_more.py $MORE
n=$(basename $t); B=/scratch/$USER/build_$n
(cd $t && FEX_BUILD_DIR=$B python -m crashproof.ext_build shell_cuda solid_cuda
 FEX_BUILD_DIR=$B python verif/crash/fused/bitwise_shell.py --device cuda --out $OUT/shell_$n.npz | tail -1 &
 FEX_BUILD_DIR=$B python $MORE --more --device cuda --out $OUT/more_$n.npz | tail -1 &
 FEX_BUILD_DIR=$B python verif/crash/fused/bitwise_solid.py --device cuda --suites solid fail --n 100 --out $OUT/solid_$n.npz | tail -1 &
 wait)
date
done
python verif/crash/fused/bitwise_shell.py --compare $OUT/shell_cp_fused_more2_base.npz $OUT/shell_cp_fused_more2.npz | tail -8
python verif/crash/fused/bitwise_shell.py --compare $OUT/more_cp_fused_more2_base.npz $OUT/more_cp_fused_more2.npz | tail -8
python verif/crash/fused/bitwise_solid.py --compare $OUT/solid_cp_fused_more2_base.npz $OUT/solid_cp_fused_more2.npz | tail -8
fi
echo "== done $(date)"
