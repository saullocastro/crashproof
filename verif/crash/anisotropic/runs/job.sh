#!/bin/bash
#PBS -N se_aniso
#PBS -l nodes=1:ppn=1
#PBS -l walltime=02:00:00
#PBS -j oe
#PBS -o /home/saullogiovanip/repos/crashproof/verif/crash/anisotropic/runs/job3.log
cd /home/saullogiovanip/repos/crashproof/verif/crash/anisotropic
export OMP_NUM_THREADS=1
~/bin/pyfex se_aniso.py b87_uni0_s24 b87_uni45_s24 b87_uni90_s24 b87_shear_s24 b87_uni0_s1 b87_uni45_s1 b87_uni90_s1 b87_shear_s1 h32rate_uni45_s24 h32lin_uni0_s1 h32lin_uni45_s24
