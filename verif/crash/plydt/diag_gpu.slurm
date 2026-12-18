#!/bin/bash
#SBATCH --job-name=cpdt_diag
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/%u/cp_ply_dtcollapse_runs/%x_%j.out
# time-step collapse of the composite tube with PlyDamage plies: element, contact time steps,
# shape and damage of the controlling elements (diag_dt.py); OPT passes further options
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_ply_dtcollapse TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_ply_dtcollapse
R=/scratch/$USER/cp_ply_dtcollapse_runs
TUBE="$R/ctube_0000.rad $R/ctube_0001.rad"
# VARIANTS: "tag|options;tag|options"
VARIANTS=${VARIANTS:-"base|--tend 0.34"}
IFS=';' read -ra VS <<< "$VARIANTS"
for v in "${VS[@]}"; do
  TAG=${v%%|*}; OPT=${v#*|}
  echo "== diag $TAG $(date) OPT=$OPT"
  python verif/crash/plydt/diag_dt.py $TUBE --kind full --device cuda --npz $R/diag_$TAG.npz $OPT
done
echo "== done $(date)"
