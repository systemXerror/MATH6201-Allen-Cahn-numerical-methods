"""Spatial refinement check for the nonlinear Allen-Cahn runs.

For each epsilon we solve the same problem on grids with N = 256, 512 and
1024 points, using the same (very small) time step on every grid. We then
measure how much the answer changes each time the grid is doubled:

    gap 256/512   = L2 difference between the N=256 and N=512 answers
    gap 512/1024  = L2 difference between the N=512 and N=1024 answers

For a second-order method, halving h should shrink the gap by about 4,
so the "gap ratio" column should be close to 4.

Run it from the project folder:   python allen_cahn_grid_check.py
"""

from allen_cahn import l2_error, make_grid, run_simulation, smooth_initial_profile

FINAL_TIME = 1.2
NUM_STEPS = 16384            # the same fine time step on every grid
EPSILONS = (0.02, 0.04, 0.08)
GRID_SIZES = (256, 512, 1024)


def solve_on_grid(n, eps):
    """Solve with semi-implicit Euler on an n-point grid; return final u."""
    x, _ = make_grid(n)
    # Same smooth starting function on every grid (no grid-dependent noise).
    initial_u = smooth_initial_profile(x)
    result = run_simulation(initial_u, eps, FINAL_TIME, NUM_STEPS, "semi-implicit")

    if not result.completed or result.escaped:
        raise RuntimeError(f"Unexpected run status for eps={eps}, N={n}")
    return result.final_u


def main():
    print(" eps       gap 256/512     gap 512/1024    gap ratio")

    for eps in EPSILONS:
        coarse, medium, fine = [solve_on_grid(n, eps) for n in GRID_SIZES]

        # Every second point of a finer grid sits exactly on a coarser grid
        # point, so fine[::2] picks out the values we can compare directly.
        gap_coarse = l2_error(coarse, medium[::2])
        gap_fine = l2_error(medium, fine[::2])
        ratio = gap_coarse / gap_fine

        print(f"{eps:5.2f}       {gap_coarse:.4e}      {gap_fine:.4e}       {ratio:.3f}")


if __name__ == "__main__":
    main()
