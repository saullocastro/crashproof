#!/bin/bash
#SBATCH --job-name=cpdd_diag
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/%u/cp_dt_damaged_runs/%x_%j.out
# contact energy and late time step of the composite tube (diag_contact.py), one run per entry
# of RUNS ("tag|options;...")
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_dt_damaged TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_dt_damaged
R=/scratch/$USER/cp_dt_damaged_runs
TUBE="/scratch/$USER/cp_ply_dtcollapse_runs/ctube_0000.rad /scratch/$USER/cp_ply_dtcollapse_runs/ctube_0001.rad"
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_shell import _ext; _ext(torch.device('cuda')); print('built in %.0f s' % (time.time()-t))"
IFS=';' read -ra RS <<< "${RUNS:-dtdel10|--dtdel-ratio 0.1}"
for v in "${RS[@]}"; do
  TAG=${v%%|*}; OPT=${v#*|}
  echo "== diag $TAG ($OPT) $(date)"
  srun python verif/crash/plydt/diag_contact.py $TUBE --device cuda --tend ${TEND:-2} --npz $R/diag_contact_$TAG.npz $OPT
done
echo "== done $(date)"
