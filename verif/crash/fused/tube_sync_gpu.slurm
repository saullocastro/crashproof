#!/bin/bash
#SBATCH --job-name=fex_sync
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/%u/fex_runs/logs/%x_%j.out
# Host synchronisations of the crash-tube increment (Tom's 1.41 mm tube, compiled shells and contact):
# ms per increment, profile, synchronisations by source line, nsys API summary, and 1000-increment
# records (save: reference of a code version; ref: comparison with REF).
# SRC: copy of the repository; TAG: name of the records; STEPS: subset of "time profile syncs nsys save2 ref"
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null
source /scratch/$USER/envs/gtv/bin/activate
export XDG_CACHE_HOME=/scratch/$USER/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-/scratch/$USER/fex_build_sync} TORCH_CUDA_ARCH_LIST=8.0
nvidia-smi -L
SRC=${SRC:-/scratch/$USER/fextorch_sync}
cd $SRC; cat HEAD_COMMIT 2>/dev/null
D=/scratch/$USER/fex_runs/tube141
OUT=/scratch/$USER/fex_runs/tube_sync; mkdir -p $OUT
TAG=${TAG:-run}
N=${N:-1000}
T="python verif/crash/fused/check_tube.py $D/tube_crash_0000.rad $D/tube_crash_0001.rad --device cuda --kind full"
for st in ${STEPS:-time profile syncs nsys save2}; do
    echo "== $st $(date)"
    case $st in
        time) $T --mode time --which full --n $N --warm 20 ;;
        timeeager) $T --mode time --which full --n $N --warm 20 --graph off ;;
        timehost) $T --mode time --which full --n $N --warm 20 --device-time off ;;
        timetorchrigid) $T --mode time --which full --n $N --warm 20 --no-fuse-rigid ;;
        syncseager) $T --mode syncs --n 50 --warm 20 --graph off ;;
        refeager) $T --mode ref --n $N --ref $OUT/base_a.npz --graph off ;;
        refhost) $T --mode ref --n $N --ref $OUT/base_a.npz --device-time off ;;
        nsyseager) /apps/generic/cuda-12.1/bin/nsys profile -o $OUT/nsys_${TAG}e_$SLURM_JOB_ID -t cuda,nvtx,osrt --force-overwrite true \
                  $T --mode time --which full --n 100 --warm 20 --graph off > /dev/null 2>&1
              /apps/generic/cuda-12.1/bin/nsys stats -r cuda_api_sum,cuda_gpu_kern_sum --format table $OUT/nsys_${TAG}e_$SLURM_JOB_ID.nsys-rep 2>&1 | head -60 ;;
        profile) $T --mode profile --n 300 --warm 0 ${PROFOPT:---graph off} ;;
        syncs) $T --mode syncs --n 50 --warm 20 ;;
        nsys) /apps/generic/cuda-12.1/bin/nsys profile -o $OUT/nsys_${TAG}_$SLURM_JOB_ID -t cuda,nvtx,osrt --force-overwrite true \
                  $T --mode time --which full --n 100 --warm 20 > /dev/null 2>&1
              /apps/generic/cuda-12.1/bin/nsys stats -r cuda_api_sum,cuda_gpu_kern_sum --format table $OUT/nsys_${TAG}_$SLURM_JOB_ID.nsys-rep 2>&1 | head -80 ;;
        save2) $T --mode save --n $N --out $OUT/${TAG}_a.npz
               $T --mode save --n $N --out $OUT/${TAG}_b.npz
               python -c "
import numpy as np
a, b = np.load('$OUT/${TAG}_a.npz'), np.load('$OUT/${TAG}_b.npz')
r = lambda x, y: float(np.abs(x - y).max() / max(np.abs(y).max(), 1e-300))
print('spread a vs b:', '  '.join('%s %.2e' % (k, r(a[k], b[k])) for k in ('u1000', 'v1000', 'w1000', 'sig1000', 'E', 'DT', 'rigid') if k in a))
" ;;
        save) $T --mode save --n $N --out $OUT/${TAG}_a.npz ;;
        ref) for R in ${REF:-$OUT/base_a.npz $OUT/base_b.npz}; do $T --mode ref --n $N --ref $R; done ;;
    esac
done
echo "== done $(date)"
