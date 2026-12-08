#!/bin/bash
#SBATCH --job-name=fex_spread
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# Run-to-run spread of the crash tube over 1000 increments: NB runs of the reference code (copy BASE,
# build BASEBUILD) and NN runs of the new code (copy SRC) with OPT (e.g. "--graph off"), then the
# relative differences of every pair (u, v, w, sig at increment 1000, energies, dt).
# PRE: shell commands run first (e.g. a debug run).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
D=/scratch/$USER/fex_runs/tube141
OUT=/scratch/$USER/fex_runs/tube_sync; mkdir -p $OUT
SRC=${SRC:-/scratch/$USER/fextorch_sync}
BASE=${BASE:-/scratch/$USER/fextorch_sync_base}
ARGS="$D/tube_crash_0000.rad $D/tube_crash_0001.rad --device cuda --kind full"
TAG=${TAG:-new}
cd $SRC; cat HEAD_COMMIT
if [ -n "$PRE" ]; then echo "== pre $(date)"; eval "$PRE"; fi
for k in $(seq 1 ${NB:-0}); do
    echo "== base run $k $(date)"
    (cd $BASE; FEX_BUILD_DIR=${BASEBUILD:-/scratch/$USER/fex_build_sync_base} python verif/crash/fused/check_tube.py $ARGS \
        --mode save --n 1000 --out $OUT/basex_${SLURM_JOB_ID}_$k.npz)
done
for k in $(seq 1 ${NN:-0}); do
    echo "== new run $k ($OPT) $(date)"
    FEX_BUILD_DIR=${NEWBUILD:-/scratch/$USER/fex_build_sync} python verif/crash/fused/check_tube.py $ARGS --mode save --n 1000 \
        --out $OUT/${TAG}_${SLURM_JOB_ID}_$k.npz $OPT
done
echo "== pairs $(date)"
python - <<PY
import glob, itertools, numpy as np
fs = sorted(glob.glob('$OUT/base_[ab].npz') + glob.glob('$OUT/basex_*.npz')) + sorted(glob.glob('$OUT/${TAG}*_${SLURM_JOB_ID}_*.npz'))
D = {f.split('/')[-1][:-4]: np.load(f) for f in fs}
r = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
for a, b in itertools.combinations(D, 2):
    A, B = D[a], D[b]
    print('%-22s %-22s ' % (a, b) + '  '.join('%s %.2e' % (k, r(A[k], B[k])) for k in ('u1000', 'v1000', 'w1000', 'sig1000', 'u500', 'E', 'DT')))
PY
echo "== done $(date)"
