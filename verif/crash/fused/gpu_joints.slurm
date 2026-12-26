#!/bin/bash
#SBATCH --job-name=cp_joints
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --signal=B:TERM@120
#SBATCH --output=/scratch/%u/%x_%j.out
# Spot welds, fasteners, springs without mass and cohesive interfaces with their layer contact on a GPU: compiled against torch, device time
# and CUDA graphs. From the root of a clone:
#     sbatch verif/crash/fused/gpu_joints.slurm
# STAGE (comma list, set it in the environment, not in --export; default all): tests (compiled against torch blocks, device time and graphs
# against the default mode, batches), others (the tests of the code that changed with them, two processes), time. Every case is one line,
# written when it ends. The last line is JOINTS COMPLETE, or JOINTS INCOMPLETE with the parts that did not end, also when the job reaches its
# time limit.
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source ${STAGE_ENV:-$S/envs/gtv/bin/activate}      # STAGE_ENV: a script that copies the environment to the node first
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_joints1}
STAGE=${STAGE:-tests,others,time}; has(){ [[ ,$STAGE, == *,$1,* ]]; }
OPEN=""; BAD=""
report(){ date; [ -n "$BAD" ] && echo "parts with an error or stopped by their own limit:$BAD"
[ -n "$OPEN" ] && echo "JOINTS INCOMPLETE, not ended:$OPEN" || echo "JOINTS COMPLETE"; }
trap 'trap - EXIT; [ -n "$P" ] && kill $P 2>/dev/null; report; exit 143' TERM; trap report EXIT
# part NAME SECONDS COMMAND: nothing is started that the time left does not allow; in the background, so that TERM is handled at once
part(){ n=$1 t=$2; shift 2; left=$((6900 - SECONDS)); echo "== $n $(date +%T)"
[ $left -lt 120 ] && { echo "skipped (time): $n"; return; }
timeout $((t < left ? t : left)) "$@" & P=$!; wait $P; c=$?; P=""; [ $c -eq 0 ] || BAD="$BAD $n($c)"; [ $c -eq 124 ] || OPEN="${OPEN/ $n;/}"; }
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
F=verif/crash/fused
has tests && OPEN="$OPEN joints; cohesive;"
has others && OPEN="$OPEN lines; contact7; two-processes;"
has time && OPEN="$OPEN time-joints; time-models;"
part build 1500 python -m crashproof.ext_build --all
T="python -m pytest -v -p no:cacheprovider --tb=short -rfE"
if has tests; then
part joints 1800 $T tests/test_fused_joint.py -k "(cuda or graph) and not c_"
part cohesive 1800 $T tests/test_fused_joint.py -k "(cuda or graph) and c_"
fi
if has others; then
part lines 600 $T tests/test_fused_line.py -k "cuda or graph"
part contact7 600 $T tests/test_fused_contact7.py -k "cuda or graph"
part two-processes 600 python verif/crash/distributed/check_distributed.py links/alldev layers/alldev pretension/alldev --nprocs 2 --device cuda
fi
if has time; then
part time-joints 600 python $F/time_joints.py --threads 2 --device cuda
part time-models 1200 python $F/time_joints.py --device cuda --steps 200 tie_both f_many s4 c_filtered c_normals c_layers
fi
