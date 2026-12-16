#!/bin/bash
# Wrapper used for every cavity command: python is started from this directory (the simulator package
# `source` is imported from here) with single-threaded BLAS/OpenMP. Activate an environment with
# FEniCS 2019.1, PyTorch and BoTorch before calling it (see ../../requirements.txt).
export FI_PROVIDER=tcp            # MPICH on macOS: avoids a hang in MPI_Finalize
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE  # FEniCS and PyTorch ship separate OpenMP runtimes
cd "$(dirname "$0")"
exec python "$@"
