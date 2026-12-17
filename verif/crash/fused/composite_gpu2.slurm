#!/bin/bash
#SBATCH --job-name=cpfc_gpu2
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:30:00
#SBATCH --output=/scratch/%u/cp_fused_composite_runs/%x_%j.out
# compiled layered shells on CUDA, second pass: case table with the corrected floors, one-increment
# block checks along a damaging/eroding run of the weak-ply 30k-shell tube, and the run-to-run
# scatter of the torch solver itself on the composite tube (torch,torch and fused,fused).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_composite TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_fused_composite
R=/scratch/$USER/cp_fused_composite_runs
echo "== layered shell cases on CUDA $(date)"
python verif/crash/fused/check_composite.py --device cuda --n 400
echo "== weak tube on CUDA, one-increment checks, v0 3 $(date)"
python verif/crash/fused/check_composite_decks.py $R/ctubew_0000.rad $R/ctubew_0001.rad --n 300 --v0 3 --onestep 25 --device cuda
echo "== composite tube on CUDA, 1000 increments: torch,torch / fused,fused / torch,fused $(date)"
for p in torch,torch fused,fused torch,fused; do
python verif/crash/fused/check_tube.py $R/ctube_0000.rad $R/ctube_0001.rad --mode compare --pair $p --device cuda --n 1000
done
echo "== done $(date)"
