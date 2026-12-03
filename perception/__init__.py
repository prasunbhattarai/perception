"""perception: hidden-state estimation for deformable objects (Phase 0 harness).

Re-implements the 26 Nov 2026 winning system (ParticleFormer + localised EnKF + surface graph)
and its baselines as switchable plug-ins, with common random numbers, event logging, a result
store and analysis tools. See IMPLEMENTATION_PLAN.md.
"""
__version__ = "0.1.0"


def _limit_blas_threads():
    """Cap NumPy's BLAS (OpenBLAS) threads. Measured 4 Dec 2026 on the 12-core laptop: a 270x270 solve took
    190-290 ms with the default thread count (threads thrash, worse with a second process) and 2.3 ms with 1 thread.
    Override with the environment variable PERCEPTION_BLAS_THREADS (0 = leave the library default)."""
    import os
    n = int(os.environ.get("PERCEPTION_BLAS_THREADS", "1"))
    if n <= 0:
        return
    try:
        import numpy  # noqa: F401  (load OpenBLAS first, so there is a thread pool to cap)
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=n, user_api="blas")
    except Exception:                       # threadpoolctl missing: environment variables only help before numpy loads
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, str(n))


_limit_blas_threads()
