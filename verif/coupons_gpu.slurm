#!/bin/bash
#SBATCH --job-name=fex_coupons
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# full coupons f_{UNC,OHC,NC}_S_XC420_G12p5 with the fused CUDA solver and the Abaqus EMSF, one at a time
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PIP_NO_CACHE_DIR=1 FEX_BUILD_DIR=/scratch/$USER/fex_build TORCH_EXTENSIONS_DIR=/scratch/$USER/fex_build
nvidia-smi -L
cd /scratch/$USER/repos/crashproof
R=/scratch/$USER/2026_paper_Humberto_graph_NN/runs
O=${OUT:-/scratch/$USER/fex_runs/coupons}
mkdir -p $O
for c in ${CASES:-f_UNC_S_XC420_G12p5 f_OHC_S_XC420_G12p5 f_NC_S_XC420_G12p5}; do
  echo "== $c $(date)"
  python verif/run_coupon.py $R/fe/$c/$c.inp --out-dir $O --device cuda --fused \
      --ms-npz $R/fextorch_verif/abq_massscale/ms_$c/ms_${c}_elem.npz --n-hist 2000 --n-frames 100 2>&1 | grep -v -i warning
done
echo "== done $(date)"
