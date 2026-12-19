#!/bin/bash
#SBATCH --job-name=cpce_ctest
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/cp_contact_energy_runs/%x_%j.out
# composite tube with PlyDamage plies (deck strengths, Hashin) to its end time with the run-folder
# output, one run per remedy of RUNS ("tag|options;..."), CLI summary of each; before that the
# compiled PlyDamage cases on CUDA (CASES, check_plydamage.py names)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_contact_energy TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_contact_energy
R=/scratch/$USER/cp_contact_energy_runs
TUBE="/scratch/$USER/cp_ply_dtcollapse_runs/ctube_0000.rad /scratch/$USER/cp_ply_dtcollapse_runs/ctube_0001.rad"
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_shell import _ext; _ext(torch.device('cuda')); print('built in %.0f s' % (time.time()-t))"
python -m pytest -q -p no:cacheprovider tests/test_determinism.py 2>&1 | tail -5
python verif/crash/contact_energy/check_cuda.py
echo "== done $(date)"
