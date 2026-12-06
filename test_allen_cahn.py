"""Quick automated checks for allen_cahn.py.  Run with:  python -m pytest

Each test is small and fast. The full study (with longer runs) lives in the
notebook allen_cahn_study.ipynb.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

# Let the tests import allen_cahn.py from the project folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from allen_cahn import (  # noqa: E402
    METHODS,
    count_energy_rises,
    discrete_energy,
    exact_uniform_solution,
    explicit_time_step_limits,
    fourier_amplification,
    l2_error,
    laplacian_matrix,
    make_grid,
    manufactured_solution,
    manufactured_source,
    max_error,
    predicted_amplification,
    run_simulation,
    smooth_initial_profile,
)


def test_grid_does_not_repeat_x_equals_one():
    x, h = make_grid(4)
    assert np.allclose(x, [0.0, 0.25, 0.5, 0.75])
    assert h == 0.25


def test_laplacian_wraps_around_and_kills_constants():
    n = 16
    x, h = make_grid(n)
    D = laplacian_matrix(n)
    assert D.nnz == 3 * n
    assert D[0, n - 1] == D[n - 1, 0] == 1 / h**2
    assert np.allclose(D @ np.ones(n), 0)
    sine = np.sin(2 * np.pi * x)
    eigenvalue = -4 * np.sin(np.pi / n) ** 2 / h**2
    assert np.allclose(D @ sine, eigenvalue * sine)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("phase", [-1.0, 0.0, 1.0])
def test_constant_equilibria_stay_put(method, phase):
    result = run_simulation(np.full(32, phase), 0.08, 0.25, 32, method)
    assert result.completed and not result.escaped
    assert np.max(np.abs(result.final_u - phase)) < 1e-12


@pytest.mark.parametrize("method", METHODS)
def test_uniform_ode_matches_check_in_table(method):
    # Values reported in the project check-in for u(0) = 0.35, T = 1.
    expected = {32: 7.638e-4, 64: 3.729e-4, 128: 1.842e-4, 256: 9.156e-5}
    exact = exact_uniform_solution(0.35, 1.0)
    for steps, error in expected.items():
        result = run_simulation(np.full(8, 0.35), 0.04, 1.0, steps, method)
        assert l2_error(result.final_u, exact) == pytest.approx(error, rel=1e-3)


def test_exact_uniform_solution_formula():
    for a in (0.35, -0.7, 1.0, 2.5, -3.0):
        t = 0.8
        formula = a / np.sqrt(a**2 + (1 - a**2) * np.exp(-2 * t))
        assert exact_uniform_solution(a, t) == pytest.approx(formula, rel=1e-14)
    assert exact_uniform_solution(0.0, 1.0) == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_manufactured_time_order_is_one(method):
    x, _ = make_grid(32)
    source = manufactured_source(x, 0.08, laplacian=laplacian_matrix(32))
    errors = []
    for steps in (128, 256):
        result = run_simulation(manufactured_solution(x, 0), 0.08, 0.125, steps, method, source)
        errors.append(l2_error(result.final_u, manufactured_solution(x, 0.125)))
    order = np.log2(errors[0] / errors[1])
    assert 0.9 < order < 1.1


def test_explicit_limit_formula_for_even_grid():
    n, eps = 64, 0.04
    diffusion_limit, combined_limit = explicit_time_step_limits(n, eps)
    h = 1 / n
    assert diffusion_limit == pytest.approx(h**2 / (2 * eps**2))
    assert combined_limit == pytest.approx(2 / (2 / diffusion_limit + 2))


def test_check_in_stability_table():
    """N=256, eps=0.04, T=1.2 at 0.7 and 1.3 times the explicit limit."""
    n, eps, final_time = 256, 0.04, 1.2
    x, _ = make_grid(n)
    initial_u = smooth_initial_profile(x) + 1e-6 * (-1.0) ** np.arange(n)
    _, limit = explicit_time_step_limits(n, eps)

    def run(method, factor):
        steps = round(final_time / (factor * limit))
        return run_simulation(initial_u, eps, final_time, steps, method, record_energy=True)

    explicit_small = run("explicit", 0.7)
    explicit_large = run("explicit", 1.3)
    semi_large = run("semi-implicit", 1.3)

    assert explicit_small.completed and count_energy_rises(explicit_small.energies) == 0
    assert not explicit_large.completed
    assert count_energy_rises(explicit_large.energies) == 19
    assert explicit_large.time_reached == pytest.approx(0.215, abs=5e-4)
    assert semi_large.completed and not semi_large.escaped
    assert count_energy_rises(semi_large.energies) == 0


def test_energy_of_pure_phase_is_zero():
    assert discrete_energy(np.ones(10), 0.1) == 0.0


def test_count_energy_rises_ignores_roundoff():
    assert count_energy_rises([1.0, 0.9, 0.9 + 1e-15, 1.2]) == 1
    assert count_energy_rises([]) == 0


def test_snapshots_are_saved_at_requested_steps():
    x, _ = make_grid(16)
    result = run_simulation(smooth_initial_profile(x), 0.08, 1.0, 4, "semi-implicit",
                            snapshot_steps=(0, 2, 4))
    assert sorted(result.snapshots) == [0.0, 0.5, 1.0]


def test_bad_inputs_raise_errors():
    with pytest.raises(ValueError):
        make_grid(2)
    with pytest.raises(ValueError):
        run_simulation(np.zeros(8), 0.1, 1.0, 0, "explicit")
    with pytest.raises(ValueError):
        run_simulation(np.zeros(8), 0.1, 1.0, 4, "implicit")
    with pytest.raises(ValueError):
        run_simulation(np.zeros(8), 0.1, 1.0, 4, "explicit", snapshot_steps=(5,))
    with pytest.raises(ValueError):
        l2_error([1.0, 2.0], [1.0])


def test_huge_start_is_stopped_before_any_step():
    result = run_simulation(np.full(8, 20.0), 0.1, 1.0, 4, "explicit")
    assert not result.completed and result.escaped
    assert result.time_reached == 0.0


def test_max_error():
    assert max_error([1.0, 2.0, 3.0], [1.0, 2.5, 2.0]) == 1.0
    assert max_error([1.0, 2.0], 1.5) == 0.5
    with pytest.raises(ValueError):
        max_error([1.0, 2.0], [1.0, 2.0, 3.0])


@pytest.mark.parametrize("method", METHODS)
def test_fourier_amplification_matches_theory(method):
    n, eps = 64, 0.04
    _, limit = explicit_time_step_limits(n, eps)
    steps = [0.5 * limit, 1.05 * limit] if method == "explicit" else [0.25, 0.75, 1.2]
    for dt in steps:
        for k in (0, 1, 16, 32):
            measured = fourier_amplification(n, eps, dt, k, method)
            predicted = predicted_amplification(n, eps, dt, k, method)
            assert measured == pytest.approx(predicted, abs=5e-7)


def test_semi_implicit_reaction_bounds_do_not_depend_on_h():
    for n in (32, 256):
        assert predicted_amplification(n, 0.04, 0.5, 0, "semi-implicit") == 0.0
        assert predicted_amplification(n, 0.04, 1.0, 0, "semi-implicit") == -1.0
