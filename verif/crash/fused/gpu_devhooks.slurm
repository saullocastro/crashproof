#!/bin/bash
#SBATCH --job-name=cp_devhooks
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --signal=B:TERM@120
#SBATCH --output=/scratch/%u/%x_%j.out
# Damping, shaped walls, pretension, sensors and stop criteria in the device-time mode and in CUDA graphs. From the root of a clone:
#     sbatch verif/crash/fused/gpu_devhooks.slurm
# STAGE (comma list, set it in the environment, not in --export; default all): check (all cases: default mode against device time, with the
# size of the differences), tests (also: graphs against no graphs bit for bit), time. Every case is one line, written when it ends. The last line is DEVHOOKS COMPLETE, or DEVHOOKS INCOMPLETE with the parts that
# did not end, also when the job reaches its time limit.
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source ${STAGE_ENV:-$S/envs/gtv/bin/activate}      # STAGE_ENV: a script that copies the environment to the node first
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_devhooks1}
STAGE=${STAGE:-check,tests,time}; has(){ [[ ,$STAGE, == *,$1,* ]]; }
OPEN=""; BAD=""
report(){ date; [ -n "$BAD" ] && echo "parts with an error or stopped by their own limit:$BAD"
[ -n "$OPEN" ] && echo "DEVHOOKS INCOMPLETE, not ended:$OPEN" || echo "DEVHOOKS COMPLETE"; }
trap 'trap - EXIT; [ -n "$P" ] && kill $P 2>/dev/null; report; exit 143' TERM; trap report EXIT
# part NAME SECONDS COMMAND: nothing is started that the time left does not allow; in the background, so that TERM is handled at once
part(){ n=$1 t=$2; shift 2; left=$((6900 - SECONDS)); echo "== $n $(date +%T)"
[ $left -lt 120 ] && { echo "skipped (time): $n"; return; }
timeout $((t < left ? t : left)) "$@" & P=$!; wait $P; c=$?; P=""; [ $c -eq 0 ] || BAD="$BAD $n($c)"; [ $c -eq 124 ] || OPEN="${OPEN/ $n;/}"; }
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
F=verif/crash/fused
has check && OPEN="$OPEN check-device;"
has tests && OPEN="$OPEN test-hooks; test-batch; test-others; two-processes;"
has time && OPEN="$OPEN time-60; time-120; time-240;"
part build 1200 python -m crashproof.ext_build --all
if has check; then export FEX_DETERMINISTIC=1
part check-device 1200 python $F/check_devhooks.py --device cuda
unset FEX_DETERMINISTIC; fi
if has tests; then T="python -m pytest -v -p no:cacheprovider --tb=short -rfE"
part test-hooks 2700 $T tests/test_device_hooks.py -k "(cuda or graph) and not batch"
part test-batch 900 $T tests/test_device_hooks.py -k "(cuda or graph) and batch"
part test-others 900 $T tests/test_device_loads.py tests/test_batch_device.py tests/test_fused_contact7.py -k "(cuda or graph) and (wall or support or monitors or igap3)"
part two-processes 600 python verif/crash/distributed/check_distributed.py hooks/alldev damped25/alldev kerel25/alldev bolted/alldev --nprocs 2 --device cuda
fi
if has time; then for n in 60 120 240; do
part time-$n 900 python $F/time_devloads.py hook/none hook/damping hook/relaxation hook/sphere hook/sensor hook/limits --device cuda --n $n --steps 200 --warm 100
done; fi
