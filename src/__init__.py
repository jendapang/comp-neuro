# Small matrices: multithreaded BLAS makes ssm ~20x slower through oversubscription.
# Must run before numpy is imported, so scripts import `src` first.
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
