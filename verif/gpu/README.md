# All tests that need a GPU

The suite skips these tests on a machine without CUDA (about 1550 in 40 files), so a passed suite says nothing about them. Run them before
a release and after a change of code that several blocks share:

1. Run the suite on a CPU with `--junitxml`, then `python verif/gpu/list_tests.py RESULTS.xml ... > gpu_tests.txt` in the root of the clone.
2. `sbatch verif/gpu/gpu_suite.slurm` there (one GPU, 2 h at most; the files that did not end are named in the last line, `ONLY` selects them).

Tests that need two GPUs or `nccl` are skipped on one GPU; the job counts them.
