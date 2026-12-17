#!/bin/bash
#SBATCH --job-name=fex_vn
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# notched strip (vn_strip) with the fused CUDA solver and the Abaqus EMSF
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PIP_NO_CACHE_DIR=1 FEX_BUILD_DIR=/scratch/$USER/fex_build TORCH_EXTENSIONS_DIR=/scratch/$USER/fex_build
nvidia-smi -L
cd /scratch/$USER/repos/crashproof
R=/scratch/$USER/2026_paper_Humberto_graph_NN/runs
O=${OUT:-/scratch/$USER/fex_runs/coupons}
mkdir -p $O
python verif/run_coupon.py $R/vn/vn_strip.inp --out-dir ${OUT:-/scratch/$USER/fex_runs/vn_fused} --device cuda --fused \
    --ms-npz $R/vn/ms_vn_strip_elem.npz --n-frames 100 --n-hist 1000 2>&1 | grep -v -i warning
