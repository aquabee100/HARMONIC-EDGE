"""Registered execution environment for reproducible certified campaigns.

Bitwise reproducibility of the routing response is scoped to a pinned BLAS
thread configuration: varying the thread count changes summation order inside
the linear-algebra kernels and perturbs the returned routes at the level of the
solver tolerance.

A test-only guard cannot prevent a registered table from being regenerated
under a different configuration, so campaign entry points call
``require_registered_environment()`` before producing any output.
"""

from __future__ import annotations

import os

REGISTERED_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def registered_environment_problems() -> list[str]:
    """Return a list of environment variables that are not correctly pinned."""
    return [n for n in REGISTERED_THREAD_VARS if os.environ.get(n) != "1"]


def require_registered_environment(context: str = "campaign") -> None:
    """Abort unless the registered single-threaded BLAS environment is active."""
    missing = registered_environment_problems()
    if missing:
        raise RuntimeError(
            f"{context}: registered execution environment not present. "
            "Reported results are only bitwise reproducible with "
            + ", ".join(f"{n}=1" for n in REGISTERED_THREAD_VARS)
            + f". Currently unset or different: {', '.join(missing)}."
        )
