#!/bin/bash
#SBATCH --job-name=cp_contact7
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100-small
#SBATCH --time=02:00:00
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --output=/scratch/%u/%x_%j.out
# Compiled TYPE7 and TYPE24 on CUDA. From the root of a clone with its history:
#     sbatch verif/crash/fused/gpu_contact7.slurm
# STAGE (comma list, set it in the environment, not in --export; default all): tests, bits (TYPE25 against commit 41f16d4), decks, time
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source ${STAGE_ENV:-$S/envs/gtv/bin/activate}      # STAGE_ENV: a script that copies the environment to the node first
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
export FEX_BUILD_DIR=${FEX_BUILD_DIR:-$S/build_cp_contact7}
STAGE=${STAGE:-tests,bits,decks,time}; has(){ [[ ,$STAGE, == *,$1,* ]]; }
cd ${SLURM_SUBMIT_DIR:-.}; git log --oneline -1; nvidia-smi -L; date
python -m crashproof.ext_build --all 2>&1 | tail -3
if has tests; then echo "== tests $(date)"
timeout 1500 python -m pytest -q -p no:cacheprovider -rs --durations=5 tests/test_fused_contact7.py -k "cuda or graph"
timeout 900 python -m pytest -q -p no:cacheprovider -rs --durations=5 tests/test_batch_device.py -k "contact and (cuda or graph)"
timeout 600 python -m pytest -q -p no:cacheprovider -rs tests/test_fused_contact.py tests/test_fused_tied.py tests/test_handover_type24.py -k "cuda or graph"
echo "== two processes on this slice $(date)"
timeout 600 python verif/crash/distributed/check_distributed.py contact7/all contact7/alldev contact24/all contact24/alldev --nprocs 2 --device cuda
fi
if has bits; then echo "== TYPE25, rigid bodies and ties against 41f16d4 $(date)"
B=$(mktemp -d $S/contact7_base.XXXXXX); git archive 41f16d4 crashproof csrc verif tests notebooks/data tools | tar x -C $B
W="contact rigid tied graph"; P=verif/crash/fused/bitwise_build.py
FEX_BUILD_DIR=$B/build timeout 1200 python $B/$P $W --out $B/old.npz --root $B --device cuda
timeout 600 python $P $W --out $B/new.npz --root . --device cuda
python $P --compare $B/old.npz $B/new.npz; python $P --graphs $B/new.npz; rm -rf "$B"
fi
if has decks; then echo "== crash box with TYPE7 $(date)"
timeout 600 python verif/crash/fused/check_contact_decks.py boxbeam --t-end 0.3 --device cuda
fi
if has time; then echo "== time $(date)"
# from the first folds that touch; nothing is started after 105 minutes
for q in 5 2.5 1.25; do for mode in default dev graph; do
[ $SECONDS -lt 6300 ] || { echo "skipped (time): $q $mode"; continue; }
timeout 600 python verif/crash/fused/time_contact7.py --size $q --steps 300 --device cuda --mode $mode || echo "no result: $q $mode (code $?)"
done; done
fi
date; echo CONTACT7 DONE
