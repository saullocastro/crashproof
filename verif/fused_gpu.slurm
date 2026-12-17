#!/bin/bash
#SBATCH --job-name=fex_fused
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PIP_NO_CACHE_DIR=1 FEX_BUILD_DIR=/scratch/$USER/fex_build TORCH_EXTENSIONS_DIR=/scratch/$USER/fex_build
nvidia-smi -L; which nvcc; nvcc --version | tail -1
cd /scratch/$USER/repos/crashproof
R=/scratch/$USER/2026_paper_Humberto_graph_NN/runs
echo "== fused vs torch on GPU: notched strip"
python verif/fused_check.py $R/vn/vn_strip.inp --n 300 --device cuda --ms-npz $R/vn/ms_vn_strip_elem.npz
echo "== fused vs torch on GPU: p_OHC_U"
python verif/fused_check.py $R/fe/p_OHC_U_XC420_G12p5/p_OHC_U_XC420_G12p5.inp --n 200 --device cuda
echo "== fused speed: p_OHC_U, batches"
python verif/bench_fused.py $R/fe/p_OHC_U_XC420_G12p5/p_OHC_U_XC420_G12p5.inp --n-inc 2000 --batch 1 2 4 8 16
