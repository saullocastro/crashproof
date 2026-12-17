#!/bin/bash
#SBATCH --job-name=cpfpd_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/%u/cp_fused_plydamage_runs/%x_%j.out
# compiled layered shells with PlyDamage plies on CUDA: fused vs torch on the single elements and
# the notched laminate (check_plydamage.py), the composite tube with Hashin and Puck plies (fused
# vs torch histories), ms per increment torch / fused shells / full device model, and the
# run-folder output of a tube run. STAGE selects parts: cases, tube, time, output (default all).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
# h5py (AgentOutput run folders) from a private directory, the shared venv unchanged
export PYTHONPATH=/scratch/$USER/pylib_cp_fused_plydamage${PYTHONPATH:+:$PYTHONPATH}
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=/scratch/$USER/build_cp_fused_plydamage TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
cd /scratch/$USER/cp_fused_plydamage
R=/scratch/$USER/cp_fused_plydamage_runs
TUBE="$R/ctube_0000.rad $R/ctube_0001.rad"
# weak plies and random initial velocities, so that the plies damage and elements are deleted
# within a few hundred increments (the impactor reaches the tube later)
TUBEOPT=${TUBEOPT:---strength 0.1 --v0 3}
STAGE=${STAGE:-cases,tube,time,output}
echo "== build $(date)"
python -c "import torch, time; t=time.time(); from crashproof.explicit.fused_shell import _ext; _ext(torch.device('cuda')); print('built in %.0f s' % (time.time()-t))"
if [[ $STAGE == *cases* ]]; then
echo "== single elements and laminate, fused vs torch on CUDA $(date)"
python verif/crash/fused/check_plydamage.py --device cuda $CASES
fi
if [[ $STAGE == *tube* ]]; then
echo "== tube, Hashin, fused vs torch on CUDA $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode compare --crit hashin --device cuda --n ${NCMP:-400} --every 50 $TUBEOPT
echo "== tube, Puck, fused vs torch on CUDA $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode compare --crit puck --device cuda --n ${NCMP:-400} --every 50 $TUBEOPT
fi
if [[ $STAGE == *time* ]]; then
echo "== tube timing, Hashin $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode time --crit hashin --device cuda --n 300 --warm 20 $TUBEOPT
echo "== tube timing, Puck $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode time --crit puck --device cuda --n 300 --warm 20 --which fused,full $TUBEOPT
fi
if [[ $STAGE == *output* ]]; then
for c in hashin puck; do
echo "== tube run to the end time with the run-folder output (full device model, $c, deck strengths) $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode output --crit $c --device cuda --n ${NOUT:-0} --hist-every 50 --out $R/tube_${c}_run
python -m crashproof.results $R/tube_${c}_run
done
fi
echo "== done $(date)"
