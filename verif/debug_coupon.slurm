#!/bin/bash
#SBATCH --job-name=fex_dbg
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# coupon run with checkpoints and a stop at the first non-finite state, then a step-by-step restart
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PIP_NO_CACHE_DIR=1 FEX_BUILD_DIR=/scratch/$USER/fex_build TORCH_EXTENSIONS_DIR=/scratch/$USER/fex_build TORCH_CUDA_ARCH_LIST=8.0 PYTHONUNBUFFERED=1
cd /scratch/$USER/repos/crashproof
R=/scratch/$USER/2026_paper_Humberto_graph_NN/runs
c=${CASE:-f_UNC_S_XC420_G12p5}
O=/scratch/$USER/fex_runs/debug_$c
MS=$R/fextorch_verif/abq_massscale/ms_$c/ms_${c}_elem.npz
mkdir -p $O
python verif/run_coupon.py $R/fe/$c/$c.inp --out-dir $O --device cuda --fused --ms-npz $MS \
    --n-hist 2000 --n-frames 100 --ckpt --stop-nan 2>&1 | grep --line-buffered -v -i warning
python verif/debug_restart.py $R/fe/$c/$c.inp $O/${c}_ckpt_prev.pt --ms-npz $MS --n 6000 --out $O/dbg 2>&1 | grep --line-buffered -v -i warning
