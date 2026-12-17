#!/bin/bash
#PBS -N fex_tests
#PBS -l nodes=1:ppn=2
#PBS -l walltime=01:30:00
#PBS -j oe
#PBS -o /home/saullogiovanip/repos/crashproof/verif/crash/anisotropic/runs/pytest.log
cd /home/saullogiovanip/repos/crashproof
export OMP_NUM_THREADS=2
~/bin/pyfex -m pytest -q -p no:cacheprovider tests 2>&1 | tail -15
