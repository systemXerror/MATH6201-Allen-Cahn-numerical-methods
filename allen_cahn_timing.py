"""Time one step of each method and check the stencil against a direct loop.

This finishes the check-in step "duplicate the stencil, time the updates,
and confirm the outcomes":

1. Stencil check: the sparse matrix product D @ u is compared with a
   plain Python loop that applies (u[i-1] - 2 u[i] + u[i+1]) / h^2 directly.
2. Timing: we measure the average wall-clock time of one explicit step and
   one semi-implicit step (plus the one-off cost of factoring the matrix).
3. Outcome check: one explicit step and one semi-implicit step are compared
   with the same formulas written out by hand.

Timings depend on your computer, so they will differ from run to run.

Run it from the project folder:   python allen_cahn_timing.py
"""

import time

import numpy as np
from scipy.sparse import identity
from scipy.sparse.linalg import spsolve

from allen_cahn import (
    METHODS,
    explicit_time_step_limits,
    laplacian_matrix,
    make_grid,
    make_time_stepper,
    reaction,
    smooth_initial_profile,
)

EPS = 0.04
REPEATS = 2000           # how many steps to average over
GRID_SIZES = (256, 1024, 4096)


def laplacian_by_loop(u):
    """Apply the periodic second difference with an ordinary for-loop."""
    n = len(u)
    h = 1.0 / n
    result = np.zeros(n)
    for i in range(n):
        left = u[(i - 1) % n]
        right = u[(i + 1) % n]
        result[i] = (left - 2 * u[i] + right) / h**2
    return result


def check_stencil_and_steps(n):
    """Return the largest differences between the library and hand formulas."""
    x, _ = make_grid(n)
    u = smooth_initial_profile(x)
    _, dt_limit = explicit_time_step_limits(n, EPS)
    dt = 0.5 * dt_limit

    # 1. Matrix product versus direct loop.
    stencil_gap = np.max(np.abs(laplacian_matrix(n) @ u - laplacian_by_loop(u)))

    # 3. One step of each method versus a hand-written version.
    diffusion_of_u = EPS**2 * laplacian_by_loop(u)
    explicit_by_hand = u + dt * (diffusion_of_u + reaction(u))
    explicit_gap = np.max(np.abs(make_time_stepper(n, EPS, dt, "explicit")(u) - explicit_by_hand))

    system_matrix = identity(n, format="csc") - dt * EPS**2 * laplacian_matrix(n)
    semi_by_hand = spsolve(system_matrix, u + dt * reaction(u))
    semi_gap = np.max(np.abs(make_time_stepper(n, EPS, dt, "semi-implicit")(u) - semi_by_hand))

    return stencil_gap, explicit_gap, semi_gap


def seconds_per_step(n, method):
    """Return (setup seconds, average seconds per step) for one method."""
    x, _ = make_grid(n)
    u = smooth_initial_profile(x)
    _, dt_limit = explicit_time_step_limits(n, EPS)
    dt = 0.5 * dt_limit   # a step that is stable for both methods

    start = time.perf_counter()
    take_step = make_time_stepper(n, EPS, dt, method)
    setup_time = time.perf_counter() - start

    start = time.perf_counter()
    for _ in range(REPEATS):
        u = take_step(u)
    step_time = (time.perf_counter() - start) / REPEATS
    return setup_time, step_time


def main():
    print("Stencil and single-step checks (largest absolute difference)")
    print("     N    D@u vs loop    explicit step    semi-implicit step")
    for n in GRID_SIZES:
        stencil_gap, explicit_gap, semi_gap = check_stencil_and_steps(n)
        print(f"{n:6d}    {stencil_gap:11.3e}    {explicit_gap:13.3e}    {semi_gap:18.3e}")
        # Allow for roundoff, which grows with 1/h^2 (the size of D's entries).
        scale = n**2
        assert stencil_gap < 1e-12 * scale
        assert explicit_gap < 1e-12 and semi_gap < 1e-12

    print(f"\nTiming with eps = {EPS}, average over {REPEATS} steps")
    print("     N           method    setup (ms)    per step (microseconds)")
    for n in GRID_SIZES:
        for method in METHODS:
            setup_time, step_time = seconds_per_step(n, method)
            print(f"{n:6d}    {method:>13}    {1e3 * setup_time:10.3f}    {1e6 * step_time:12.2f}")

    print("\nAll stencil and step checks passed.")


if __name__ == "__main__":
    main()
