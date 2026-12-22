#!/bin/bash
#SBATCH --job-name=cpf_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/%u/cp_followups_runs/%x_%j.out
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_followups TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_followups
echo "== fused vs torch on CUDA (time step in the kernel, TShell8 tangent) $(date)"
python verif/crash/fused/check_solid.py --device cuda --det --n 1000 h1_jc h1_tab3 h1_jc_physical_jaumann_tan h1_jc_stiffness_corotational_tan h1_tab3_physical_tan cant_jc cant_jc_phys_tan cant_jc_phys_tan_radioss ts1_el ts1_jc ts1_jc_hgel ts1_jc_N3_hgmin ts1_tab3_N5_centre ts1_jc_N5_radioss tsc_el tsc_jc
echo "== one increment from the same state on CUDA $(date)"
python verif/crash/fused/check_solid.py --device cuda --det --onestep --n 3000 cant_jc_phys_tan tsc_jc tsc_jc_N3_centre
echo "== timing: one plastic Hex8R block, time step torch vs compiled $(date)"
python verif/crash/fused/time_hex_dt.py --device cuda --n 60 --steps 200
python verif/crash/fused/time_hex_dt.py --device cuda --n 120 --steps 100
echo "== CUDA tests $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_solid.py -k cuda
echo "== done $(date)"
