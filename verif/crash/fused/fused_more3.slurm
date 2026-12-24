#!/bin/bash
#SBATCH --job-name=fm3_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/cp_fused_more3_runs/%x_%j.out
# cp_fused_more3 on CUDA. STAGE (comma list):
#   tests  CUDA tests of the touched test files
#   time   Shell3, anisotropic shells and foams, torch against compiled (time_shell_fail.py)
#   check  every second case of check_shell3_aniso.py and all of check_foam.py against torch on the GPU
#   bit    compiled shells and solids that compiled before: dumps of the old module (OLD, made by
#          fused_more2.slurm with kernel sources identical to 65f05b5) against the new one, bitwise
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TORCH_CUDA_ARCH_LIST=8.0
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_more3
OUT=/scratch/$USER/cp_fused_more3_runs
OLD=/scratch/$USER/cp_fused_more2_runs
STAGE=${STAGE:-time,tests,bit,check}
V=verif/crash/fused
nvidia-smi -L
cd /scratch/$USER/cp_fused_more3
git log --oneline -1
date
python -m crashproof.ext_build shell_cuda solid_cuda contact_cuda rigid_cuda 2>&1 | grep -vE "warning|note:|^ +[|^]" | tail -8
date
if [[ ,$STAGE, == *,time,* ]]; then
for sc in 1.5 3; do
python $V/time_shell_fail.py --device cuda --scale $sc --mat hill yld --steps 40
python $V/time_shell_fail.py --device cuda --scale $sc --mat jc ftab3 --tri
done
for sc in 1.5 3; do python $V/time_shell_fail.py --device cuda --scale $sc --mat f4rate c00 --foam; done
date
fi
if [[ ,$STAGE, == *,tests,* ]]; then
T="python -m pytest -q -p no:cacheprovider -rs -k cuda"
$T tests/test_fused_shell3.py tests/test_fused_foam.py tests/test_restart_compiled.py > $OUT/tests_a.txt 2>&1 &
$T tests/test_fused_shell.py tests/test_fused_shell_fail.py tests/test_fused_solid.py tests/test_fused_fail.py > $OUT/tests_b.txt 2>&1 &
wait; tail -n 25 $OUT/tests_[ab].txt
date
fi
if [[ ,$STAGE, == *,bit,* ]]; then
python $V/bitwise_shell.py --device cuda --out $OUT/shell_new.npz | tail -1 &
python $V/bitwise_shell.py --more --device cuda --out $OUT/more_new.npz | tail -1 &
python $V/bitwise_solid.py --device cuda --suites solid fail --n 100 --out $OUT/solid_new.npz | tail -1 &
wait
python $V/bitwise_shell.py --compare $OLD/shell_cp_fused_more2.npz $OUT/shell_new.npz | tail -8
python $V/bitwise_shell.py --compare $OLD/more_cp_fused_more2.npz $OUT/more_new.npz | tail -8
python $V/bitwise_solid.py --compare $OLD/solid_cp_fused_more2.npz $OUT/solid_new.npz | tail -8
date
fi
if [[ ,$STAGE, == *,check,* ]]; then
for i in 0 2; do python $V/check_shell3_aniso.py --device cuda --n 150 --part $i/4 > $OUT/shell3_aniso_cuda_$i.txt 2>&1 & done
python $V/check_foam.py --device cuda --n 150 > $OUT/foam_cuda.txt 2>&1 &
wait
cat $OUT/shell3_aniso_cuda_[02].txt $OUT/foam_cuda.txt
date
fi
echo "== done $(date)"
