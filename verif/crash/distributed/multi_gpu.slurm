#!/bin/bash
#SBATCH --account=research-ae-asm
#SBATCH --partition=gpu-a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=6
#SBATCH --mem-per-cpu=7900M
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/%u/cp_multigpu1_runs/%x_%j.out
# two GPUs of one node, nccl: the cases of check_distributed.py against one GPU, then ms per increment on 1 and 2 GPUs.
# The CUDA modules are built beforehand (python -m crashproof.ext_build --cuda, no GPU needed).
module load 2024r1 2>/dev/null; module load python/3.11.9 2>/dev/null
module load cuda/12.1 2>/dev/null || module load cuda/12.5 2>/dev/null
S=/scratch/$USER; source $S/envs/gtv/bin/activate
export XDG_CACHE_HOME=$S/.cache PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 FEX_BUILD_DIR=$S/build_cp_multigpu1
cd $S/cp_multigpu1; V=verif/crash/distributed
nvidia-smi -L; nvidia-smi topo -m; hostname; cat COMMIT; date
srun python $V/check_distributed.py --device cuda --backend nccl --nprocs 2; date
for r in 1 2; do srun python $V/time_distributed.py --device cuda --backend nccl --nprocs 1 2 --scale 2; done; date
srun python $V/time_distributed.py --device cuda --backend nccl --nprocs 1 2 --scale 4 --modes device; date
echo MG DONE
