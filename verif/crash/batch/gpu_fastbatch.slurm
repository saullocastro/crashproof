#!/bin/bash
#SBATCH --job-name=cp_fastbatch
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --output=/scratch/%u/%x_%j.out
# Batches of designs in the device-time mode and in CUDA graphs. From the root of a clone with its history:
#     sbatch verif/crash/batch/gpu_fastbatch.slurm
# STAGE (comma list, default all): tests, check (batches against own runs), bits (default modes against commit 467a229), time
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source ${STAGE_ENV:-$S/envs/gtv/bin/activate}      # STAGE_ENV: a script that copies the environment to the node first
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_fastbatch1}
STAGE=${STAGE:-tests,check,time,bits}; has(){ [[ ,$STAGE, == *,$1,* ]]; }
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
python -m crashproof.ext_build --all 2>&1 | tail -3
if has tests; then echo "== tests $(date)"
timeout 1800 python -m pytest -q -p no:cacheprovider -rs --durations=5 tests/test_batch_device.py -k "cuda or graph"
timeout 900 python -m pytest -q -p no:cacheprovider -rs tests/test_batch_models.py tests/test_fused_graph.py tests/test_device_loads.py -k "cuda or graph"
fi
if has check; then export FEX_DETERMINISTIC=1
echo "== batches, device time $(date)"; timeout 600 python verif/crash/batch/check_batch.py --device cuda --device-time
echo "== batches, CUDA graphs $(date)"; timeout 600 python verif/crash/batch/check_batch.py --device cuda --graph
unset FEX_DETERMINISTIC; fi
if has time; then echo "== time $(date)"
# 100 increments of warm-up in the plates, a crush of 30 mm in the tubes; two series of 300 increments; nothing is started after 95 minutes
run(){ [ $SECONDS -lt 5700 ] || { echo "skipped (time): $*"; return; }; timeout 400 python verif/crash/batch/time_batch.py $1 all $2 2 cuda 300 $3 || echo "no result: $* (code $?)"; }
for K in 1 4 8 16; do for m in plate:10 plate:30 tube:5 tube:2.5 plate:100; do for mode in graph device default; do
[ $m$K$mode = tube:2.516default ] || run $m $K $mode                    # gave no result in 300 s (job 2329513)
done; done; done
for mode in devsep graphsep; do run tube:5 16 $mode; done
fi
if has bits; then echo "== default modes against 467a229 $(date)"; export FEX_DETERMINISTIC=1
B=$(mktemp -d $S/fastbatch_base.XXXXXX); git archive 467a229 crashproof csrc verif tests notebooks/data tools | tar x -C $B
(cd $B && python -m crashproof.ext_build --all 2>&1 | tail -1)
# the two versions run side by side on the same GPU; every case is written when it ends
for q in $B .; do n=$(basename $(realpath $q)); timeout ${BITS_S:-5400} python verif/crash/batch/bitwise_base.py $q $B/$n.jsonl --device cuda > $B/$n.txt 2>&1 || echo "$n: code $?" & done; wait
tail -n 200 $B/*.txt
python verif/crash/batch/bitwise_base.py --compare $B/$(basename $B).jsonl $B/$(basename $(realpath .)).jsonl \
    && { echo "BITS SAME"; rm -rf "$B"; } || echo "BITS DIFFER OR INCOMPLETE, files kept in $B"
fi
date; echo FASTBATCH DONE
