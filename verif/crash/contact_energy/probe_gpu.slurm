#!/bin/bash
#SBATCH --job-name=cpce_probe
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:30:00
#SBATCH --output=/scratch/%u/cp_contact_energy_runs/%x_%j.out
# where two identical GPU runs of the composite tube part (repro_probe.py), without and with
# the deterministic option (PROBE_ARGS: extra options of the probe)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_contact_energy TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_contact_energy
TUBE="/scratch/$USER/cp_ply_dtcollapse_runs/ctube_0000.rad /scratch/$USER/cp_ply_dtcollapse_runs/ctube_0001.rad"
for d in "" "--deterministic"; do
  echo "== probe $d $PROBE_ARGS $(date)"
  srun python verif/crash/contact_energy/repro_probe.py $TUBE --n ${N:-3000} $d $PROBE_ARGS
done
echo "== done $(date)"
