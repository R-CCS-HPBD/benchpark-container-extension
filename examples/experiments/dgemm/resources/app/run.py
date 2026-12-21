# SPDX-License-Identifier: Apache-2.0
"""Time C = A @ B in double precision, with a separate correctness check."""
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


def measure(size, repeats):
    if not 32 <= size <= 4096 or not 1 <= repeats <= 100:
        raise ValueError("Use size=32..4096 and repeats=1..100")
    rng = np.random.default_rng(42)
    a, b = (rng.standard_normal((size, size)) for _ in range(2))
    c = np.empty_like(a)
    times = []
    with threadpool_limits(limits=1, user_api="blas"):
        np.matmul(a, b, out=c)
        for _ in range(repeats):
            start = perf_counter_ns()
            np.matmul(a, b, out=c)
            times.append((perf_counter_ns() - start) / 1e9)
        # Verify the matrix action on an independent vector outside the timer.
        x = rng.standard_normal(size)
        if not np.isfinite(c).all():
            raise ValueError("Non-finite DGEMM output")
        np.testing.assert_allclose(c @ x, a @ (b @ x), rtol=1e-9, atol=1e-8)
        blas = threadpool_info()
    elapsed = median(times)
    return dict(size=size, seconds=times, median_seconds=elapsed,
                gflops=2 * size**3 / elapsed / 1e9, blas=blas, numpy=np.__version__)


if __name__ == "__main__":
    result = measure(*map(int, sys.argv[1:]))
    Path("/results/dgemm.json").write_text(json.dumps(result, indent=2))
    print("DGEMM_GFLOPS", result["gflops"])
    print("DGEMM_MEDIAN_SECONDS", result["median_seconds"])
    print("DGEMM_OK")
