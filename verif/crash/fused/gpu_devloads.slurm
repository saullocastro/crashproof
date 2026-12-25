#!/bin/bash
#SBATCH --job-name=cp_devloads
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --output=/scratch/%u/%x_%j.out
# Loads, driven motions, pressure, walls and mass scaling in the device-time mode and in CUDA graphs. From the root of a clone:
#     sbatch verif/crash/fused/gpu_devloads.slurm
# STAGE (comma list, default all): tests, check (all cases, default against device time and graphs), time
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source $S/envs/gtv/bin/activate
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_devloads1}
STAGE=${STAGE:-tests,check,time}; has(){ [[ ,$STAGE, == *,$1,* ]]; }
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
python -m crashproof.ext_build --all 2>&1 | tail -3
if has tests; then
python -m pytest -q -p no:cacheprovider -rs --durations=5 tests/test_device_loads.py tests/test_design_checks_device.py
python -m pytest -q -p no:cacheprovider -rs tests/test_fused_graph.py tests/test_restart_compiled.py tests/test_distributed.py -k "cuda or graph"
fi
if has check; then export FEX_DETERMINISTIC=1
echo "== device time $(date)"; python verif/crash/fused/check_devloads.py --device cuda
echo "== CUDA graphs $(date)"; python verif/crash/fused/check_devloads.py --device cuda --graph
unset FEX_DETERMINISTIC; fi
if has time; then echo "== time $(date)"; python verif/crash/fused/time_devloads.py --device cuda --n 60 120 240 --steps 200 --warm 100; fi
date; echo DEVLOADS DONE
