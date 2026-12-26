#!/bin/bash
#SBATCH --job-name=cp_gpusuite
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --signal=B:TERM@120
#SBATCH --output=/scratch/%u/%x_%j.out
# The tests of gpu_tests.txt (see README.md), one process per file. From the root of a clone: sbatch verif/gpu/gpu_suite.slurm
# ONLY (set it in the environment, not in --export): names of files without tests/ and .py, separated by blanks. The last line is
# GPU SUITE PASSED, or GPU SUITE FAILED / INCOMPLETE with the files.
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
LIST=${LIST:-${SLURM_SUBMIT_DIR:-$PWD}/gpu_tests.txt}      # before a STAGE_ENV script moves the run to the node
S=/scratch/$USER; source ${STAGE_ENV:-$S/envs/gtv/bin/activate}
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_gpusuite}
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
# files whose tests ran on a GPU last in jobs of their own come last
LATE="test_batch_device test_fused_contact7 test_fused_joint test_fused_line test_device_loads test_device_hooks"
F=$(sed 's#^tests/##; s#\.py::.*##' $LIST | sort -u); FIRST=$(for f in $F; do [[ " $LATE " == *" $f "* ]] || echo $f; done)
OPEN=" ${ONLY:-$(echo $FIRST) $LATE} "; BAD=""; N=0
report(){ date; echo "$N files ended"; [ -n "$BAD" ] && echo "GPU SUITE FAILED:$BAD"; [ -n "${OPEN// /}" ] && echo "GPU SUITE INCOMPLETE, not ended:$OPEN"
[ -z "$BAD${OPEN// /}" ] && echo "GPU SUITE PASSED"; }
trap 'trap - EXIT; [ -n "$P" ] && kill $P 2>/dev/null; report; exit 143' TERM; trap report EXIT
python -m crashproof.ext_build --all || exit 1
D=$(mktemp -d); T=$(date +%s)
for f in $OPEN; do
  grep "^tests/$f\.py::" $LIST > $D/ids; echo "== $f, $(wc -l < $D/ids) tests, $(date +%T)"
  python -m pytest -q -p no:cacheprovider -rs --tb=short "@$D/ids" & P=$!; wait $P; c=$?; P=""
  [ $c = 0 ] || BAD="$BAD $f($c)"; OPEN="${OPEN/ $f / }"; N=$((N + 1))
done
