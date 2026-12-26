#!/bin/bash
#SBATCH --job-name=cp_matrix
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --signal=B:TERM@120
#SBATCH --output=/scratch/%u/%x_%j.out
# Pairs of features on a GPU: compiled blocks, device time, CUDA graphs, batches and restarts against torch blocks on the GPU, and the
# closed forms of the free rows. From the root of a clone:
#     sbatch verif/crash/matrix/gpu_matrix.slurm
# STAGE (comma list, set it in the environment, not in --export; default all): free, test (the rows of tests/test_matrix.py), rows (every
# fourth row, as many as the time allows, START: number of the first one, STEP). Every row prints its result when it ends, one line per way. The last
# line is MATRIX COMPLETE, or MATRIX INCOMPLETE with the stages that did not end and the row to continue with.
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source ${STAGE_ENV:-$S/envs/gtv/bin/activate}
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_matrix1}
STAGE=${STAGE:-free,test,rows}; has(){ [[ ,$STAGE, == *,$1,* ]]; }
OPEN=""; BAD=""
report(){ date; [ -n "$BAD" ] && echo "parts with a difference, an error or stopped by their own limit:$BAD"
[ -n "$OPEN" ] && echo "MATRIX INCOMPLETE, not ended:$OPEN" || echo "MATRIX COMPLETE"; }
trap 'trap - EXIT; [ -n "$P" ] && kill $P 2>/dev/null; report; exit 143' TERM; trap report EXIT
part(){ n=$1 t=$2; shift 2; left=$((6900 - SECONDS)); echo "== $n $(date +%T)"
[ $left -lt 120 ] && { echo "skipped (time): $n"; return; }
timeout $((t < left ? t : left)) "$@" & P=$!; wait $P; c=$?; P=""; [ $c -eq 0 ] || BAD="$BAD $n($c)"; [ $c -eq 124 ] || OPEN="${OPEN/ $n;/}"; }
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
for n in free test rows; do has $n && OPEN="$OPEN $n;"; done
part build 1500 python -m crashproof.ext_build --all
D=verif/crash/matrix
has free && part free 1500 python $D/ways.py --device cuda --rows free
has test && part test 1200 python $D/ways.py --device cuda --rows $D/rows_test.json
# without the repeats in torch, which take most of the time; every fourth row from START (0 to 3): four jobs for the whole set
W=device,recorded,batch-compiled,batch-device,restart-compiled,restart-device
has rows && part rows 6900 python $D/ways.py --device cuda --rows $D/rows.json --start ${START:-0} --step ${STEP:-4} --ways $W
