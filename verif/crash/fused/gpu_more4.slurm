#!/bin/bash
#SBATCH --account=research-ae-asm
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=7900M
#SBATCH --output=/scratch/%u/cp_gpu_more4_runs/%x_%j.out
# cp_gpu_more4 on CUDA. STAGE (comma list): bit (main against this branch, graphs off against on),
# tests (CUDA tests), time (mixed model at two scales; main and new), prof, coupon (fused solver on the coupon deck)
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source $S/envs/gtv/bin/activate
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2
R=$S/cp_gpu_more4_runs; N=$S/cp_gpu_more4; B=$S/cp_gpu_more4_base; F=$N/verif/crash/fused
has(){ [[ ,$STAGE, == *,$1,* ]]; }
nvidia-smi -L; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,utilization.gpu --format=csv; hostname; date
for t in base new; do T=$B; [ $t = new ] && T=$N
(cd $T; cat COMMIT; FEX_BUILD_DIR=$S/build_cp_gpu_more4_$t python -m crashproof.ext_build --cuda 2>&1 | tail -3); done
if has bit; then
export FEX_DETERMINISTIC=1
for t in base new; do T=$B; [ $t = new ] && T=$N
echo "== states $t $(date)"
(cd $T; FEX_BUILD_DIR=$S/build_cp_gpu_more4_$t python $F/bitwise_build.py --root $T --device cuda --out $R/cuda_$t.npz contact rigid tied graph 2>&1 | tail -8)
python $F/bitwise_build.py --graphs $R/cuda_$t.npz; done
python $F/bitwise_build.py --compare $R/cuda_base.npz $R/cuda_new.npz
unset FEX_DETERMINISTIC
fi
export FEX_BUILD_DIR=$S/build_cp_gpu_more4_new; cd $N
if has time; then
for r in 1 2; do for w in "1 50 100" "2 50 100" "2 150 200"; do set -- $w; for t in base new; do T=$B; [ $t = new ] && T=$N
echo "== mixed $t repeat $r scale $1 warm $2 steps $3 $(date)"
O="--only"; [ $r = 1 ] && [ $t = new ] && O=
if [ -n "$O" ]; then (cd $T; FEX_BUILD_DIR=$S/build_cp_gpu_more4_$t python verif/crash/fused/time_mixed.py --device cuda --scale $1 --warm $2 --steps $3 --only "compiled" "compiled, device time" "compiled, CUDA graphs")
else (cd $T; FEX_BUILD_DIR=$S/build_cp_gpu_more4_$t python verif/crash/fused/time_mixed.py --device cuda --scale $1 --warm $2 --steps $3); fi
done; done; done
fi
if has prof; then
for t in base new; do T=$B; [ $t = new ] && T=$N
echo "== profile $t $(date)"; (cd $T; FEX_BUILD_DIR=$S/build_cp_gpu_more4_$t python verif/crash/fused/profile_graph.py --scale 2 --steps 100 --warm 150 --prof 20 --modes graph | cut -c1-230 | head -40); done
fi
if has coupon; then
D=$S/2026_paper_Humberto_graph_NN/runs/fe/p_OHC_U_XC420_G12p5/p_OHC_U_XC420_G12p5.inp
echo "== coupon $(date)"; python verif/bench_fused.py $D --n-inc 2000 --batch 1 1 1
for p in fp32 mixed; do python verif/bench_fused.py $D --n-inc 2000 --batch 1 1 --precision $p; done
fi
if has tests; then
echo "== CUDA tests $(date)"
python -m pytest -q -p no:cacheprovider -rs -k cuda tests/test_fused_contact.py tests/test_fused_tied.py tests/test_fused_rigid.py tests/test_contact_masses_cuda.py tests/test_restart_compiled.py tests/test_handover_type25.py tests/test_determinism.py tests/test_fused.py
python -m pytest -q -p no:cacheprovider -rs tests/test_fused_contact.py -k "nodal_arrays"
fi
if has nodal; then python -m pytest -q -p no:cacheprovider -rs tests/test_fused_contact.py -k "nodal_arrays"; fi
date; echo G4 DONE
