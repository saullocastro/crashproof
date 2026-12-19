#!/bin/bash
#SBATCH --job-name=cplc_det
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/cp_layer_contact_runs/%x_%j.out
# cost per increment of set_deterministic(True) on the A100 MIG (det_cost.py), then the
# determinism tests on CUDA
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_layer_contact TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_layer_contact
TUBE="/scratch/$USER/cp_ply_dtcollapse_runs/ctube_0000.rad /scratch/$USER/cp_ply_dtcollapse_runs/ctube_0001.rad"
echo "== tests $(date)"
srun python -m pytest -q -p no:cacheprovider tests/test_determinism.py 2>&1 | tail -5
echo "== plates $(date)"
srun python verif/crash/layer_contact/det_cost.py --cases plate7,platecc --nx 40 --n 300 --rep 2
srun python verif/crash/layer_contact/det_cost.py --cases plate7,platecc --nx 70 --n 200 --rep 2
echo "== tube $(date)"
srun python verif/crash/layer_contact/det_cost.py --cases tube_torch --n 200 --rep 2 --tube $TUBE
srun python verif/crash/layer_contact/det_cost.py --cases tube_full --n 2000 --warm 200 --rep 2 --tube $TUBE
echo "== done $(date)"
