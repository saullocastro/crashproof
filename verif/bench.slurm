#!/bin/bash
#SBATCH --job-name=fex_bench
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=00:40:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null || { module load 2025; module load python/3.11.9; }
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PIP_NO_CACHE_DIR=1
nvidia-smi -L
cd /scratch/$USER/repos/crashproof
DECK=/scratch/$USER/2026_paper_Humberto_graph_NN/runs/fe/p_OHC_U_XC420_G12p5/p_OHC_U_XC420_G12p5.inp
echo "== elastic stand-in"; python verif/bench_coupon.py $DECK --device cuda --n-inc 500 --batch 1 2 4 8
echo "== ccf3d compact search"; python verif/bench_coupon.py $DECK --device cuda --n-inc 500 --batch 1 4 --ccf
echo "== ccf3d capacity 20000"; python verif/bench_coupon.py $DECK --device cuda --n-inc 500 --batch 1 --ccf --search 20000
