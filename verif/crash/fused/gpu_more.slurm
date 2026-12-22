#!/bin/bash
#SBATCH --job-name=cgm_gpu
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=03:50:00
#SBATCH --output=/scratch/%u/cp_gpu_more_runs/%x_%j.out
# cp_gpu_more on CUDA: compiled CCF3D plies in the layered shell block (check_ccf3d.py cases and
# the composite tube, fused vs torch), the CUDA tests (CCF3D plies, contact masses of massless
# rigid and tied nodes incl. CUDA graphs, the earlier shell/solid CUDA tests), the time per
# increment of the CCF3D tube (torch, compiled shells, full device model) and of the PlyDamage
# tube with the old (31cd578, plies in the kernel arguments) and the new build (ply buffer).
# STAGE: tests, cases, tube, time, regress (default all).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TORCH_CUDA_ARCH_LIST=8.0
export FEX_BUILD_DIR=/scratch/$USER/build_cp_gpu_more
nvidia-smi -L
R=/scratch/$USER/cp_gpu_more_runs
TUBE="$R/ctube_0000.rad $R/ctube_0001.rad"
cd /scratch/$USER/cp_gpu_more
STAGE=${STAGE:-tests,cases,tube,time,regress}
echo "== build $(date)"
python -c "
import torch, time
t = time.time()
from crashproof.explicit import fused_shell, fused_solid, fused_contact, fused_rigid
for m in (fused_shell, fused_solid, fused_contact, fused_rigid):
    m._ext(torch.device('cuda'))
print('built in %.0f s' % (time.time() - t))"
if [[ $STAGE == *tests* ]]; then
echo "== CUDA tests $(date)"
python -m pytest -q -p no:cacheprovider tests/test_fused_ccf3d.py tests/test_contact_masses_cuda.py -k "cuda" -rs
python -m pytest -q -p no:cacheprovider tests/test_contact_masses_cuda.py tests/test_contact_masses_tied.py tests/test_rigid_contact_dt.py
python -m pytest -q -p no:cacheprovider tests/test_fused_composite.py tests/test_fused_plydamage.py tests/test_fused_shell.py tests/test_fused_solid.py tests/test_fused_rigid.py -k cuda
fi
if [[ $STAGE == *cases* ]]; then
echo "== check_ccf3d on CUDA $(date)"
python verif/crash/fused/check_ccf3d.py --device cuda --singles
python verif/crash/fused/check_ccf3d.py --device cuda --shells --nshell 400
fi
if [[ $STAGE == *tube* ]]; then
echo "== CCF3D tube, compiled shells vs torch on CUDA $(date)"
python verif/crash/fused/tube_ccf3d.py $TUBE --mode compare --device cuda --n ${NCMP:-300} --every 50 --strength 0.1 --v0 3 --deterministic
echo "== CCF3D tube, one increment of the layered blocks from the same state on CUDA $(date)"
python verif/crash/fused/tube_ccf3d.py $TUBE --mode onestep --device cuda --n 300 --every 25 --strength 0.1 --v0 3
fi
if [[ $STAGE == *time* ]]; then
echo "== CCF3D tube timing (deck strengths; weak plies) $(date)"
python verif/crash/fused/tube_ccf3d.py $TUBE --mode time --device cuda --n 200 --warm 20 --blocks --deterministic
python verif/crash/fused/tube_ccf3d.py $TUBE --mode time --device cuda --n 200 --warm 20 --blocks --deterministic --strength 0.1 --v0 3
fi
if [[ $STAGE == *regress* ]]; then
echo "== PlyDamage tube timing, new build (ply buffer) $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode time --crit hashin --device cuda --n 200 --warm 20 --which fused,full --strength 0.1 --v0 3 --deterministic
echo "== PlyDamage tube timing, old build 31cd578 (plies in the kernel arguments) $(date)"
(cd /scratch/$USER/cp_gpu_more_base && FEX_BUILD_DIR=/scratch/$USER/build_cp_gpu_more_old \
  python verif/crash/fused/tube_plydamage.py $TUBE --mode time --crit hashin --device cuda --n 200 --warm 20 --which fused,full --strength 0.1 --v0 3 --deterministic)
echo "== PlyDamage tube timing, new build again $(date)"
python verif/crash/fused/tube_plydamage.py $TUBE --mode time --crit hashin --device cuda --n 200 --warm 20 --which fused,full --strength 0.1 --v0 3 --deterministic
fi
echo "== done $(date)"
