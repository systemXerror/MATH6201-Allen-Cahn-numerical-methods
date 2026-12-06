"""Solvers for the periodic one-dimensional Allen-Cahn equation.

The equation is

    du/dt = eps^2 * d2u/dx2 + u - u^3,    0 <= x < 1,

with periodic boundaries, so u(0) = u(1).

How the grid works
------------------
We use n equally spaced points x_0, x_1, ..., x_(n-1) with spacing h = 1/n.
The point x = 1 is the same place as x = 0, so it is NOT stored twice.
Because the grid wraps around, the left neighbour of the first point is the
last point, and the right neighbour of the last point is the first point.

The two time-stepping methods
-----------------------------
Let L be the diffusion matrix (eps^2 times the second-difference matrix) and
R(u) = u - u^3 the reaction term. With time step dt:

    explicit Euler:       u_new = u_old + dt * (L u_old + R(u_old) + f)
    semi-implicit Euler:  (I - dt L) u_new = u_old + dt * (R(u_old) + f)

Here f is an optional forcing ("source") term used only in the tests.
The semi-implicit method treats diffusion with the NEW values (implicitly)
and the reaction with the OLD values (explicitly).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, identity
from scipy.sparse.linalg import splu

# The two time-stepping methods this project compares.
METHODS = ("explicit", "semi-implicit")

# Safety limits used while a simulation runs (they are warnings, not theorems).
ESCAPE_LIMIT = 2.0   # if max|u| goes above this, the run is marked "escaped"
STOP_LIMIT = 10.0    # if max|u| goes above this, the run is stopped early


# ---------------------------------------------------------------------------
# Small input checks
# ---------------------------------------------------------------------------

def is_whole_number(value):
    """Return True for ints (including NumPy ints), but not for True/False."""
    if isinstance(value, bool):
        return False
    return isinstance(value, (int, np.integer))


def check_positive(value, name):
    """Raise an error unless value is a finite number bigger than zero."""
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")


def check_grid_size(n):
    """Raise an error unless n is a whole number of at least 3 points."""
    if not is_whole_number(n):
        raise ValueError("n must be an integer.")
    if n < 3:
        raise ValueError("Use at least three periodic nodes.")
    return int(n)


def to_vector(values, name, min_size=1):
    """Turn values into a 1-D float array and check it contains real numbers."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < min_size:
        raise ValueError(
            f"{name} must be a one-dimensional array with at least "
            f"{min_size} entries."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


# ---------------------------------------------------------------------------
# Grid, matrices and the basic pieces of the equation
# ---------------------------------------------------------------------------

def make_grid(n):
    """Return the n periodic grid points on [0, 1) and the spacing h."""
    n = check_grid_size(n)
    x = np.arange(n) / n          # 0, 1/n, 2/n, ..., (n-1)/n
    h = 1.0 / n
    return x, h


def laplacian_matrix(n):
    """Build the periodic second-difference matrix D (a sparse n x n matrix).

    Row i computes (u[i-1] - 2*u[i] + u[i+1]) / h^2, where the indices wrap
    around: the neighbour "before" point 0 is point n-1, and the neighbour
    "after" point n-1 is point 0.
    """
    n = check_grid_size(n)
    _, h = make_grid(n)

    rows = []
    columns = []
    values = []
    for i in range(n):
        left = (i - 1) % n      # % n makes the index wrap around
        right = (i + 1) % n
        rows += [i, i, i]
        columns += [left, i, right]
        values += [1.0, -2.0, 1.0]

    matrix = csr_matrix((values, (rows, columns)), shape=(n, n))
    matrix.sort_indices()       # keep each row's columns in increasing order
    return matrix / h**2


def reaction(u):
    """Return the reaction term u - u^3 at every grid point."""
    u = np.asarray(u, dtype=float)
    return u - u**3


def discrete_energy(u, eps):
    """Approximate the Allen-Cahn energy of the grid values u.

    E[u] = integral over [0, 1) of  eps^2/2 * (du/dx)^2 + (u^2 - 1)^2 / 4

    The slope du/dx is replaced by (u[j+1] - u[j]) / h on each grid edge
    (wrapping around at the end), and the integral by h times a sum.
    """
    check_positive(eps, "eps")
    u = to_vector(u, "u", min_size=3)
    h = 1.0 / len(u)

    next_u = np.roll(u, -1)               # next_u[j] = u[j+1], wrapping around
    slopes = (next_u - u) / h
    gradient_part = 0.5 * eps**2 * slopes**2
    potential_part = 0.25 * (u**2 - 1) ** 2
    return float(h * np.sum(gradient_part + potential_part))


def l2_error(u, exact):
    """Return the discrete L2 distance sqrt(mean((u - exact)^2)).

    On the unit interval with h = 1/n this equals sqrt(h * sum(diff^2)).
    `exact` may be a single number or an array the same length as u.
    """
    u = to_vector(u, "u")

    if np.ndim(exact) == 0:
        if not np.isfinite(exact):
            raise ValueError("exact must contain only finite values.")
        exact = np.full_like(u, float(exact))
    else:
        exact = to_vector(exact, "exact")

    if u.shape != exact.shape:
        raise ValueError("u and exact must have the same shape.")

    difference = u - exact
    return float(np.sqrt(np.mean(difference**2)))


def max_error(u, exact):
    """Return the max-norm error max|u - exact| over the grid points.

    `exact` may be a single number or an array the same length as u.
    """
    u = to_vector(u, "u")
    exact = np.broadcast_to(np.asarray(exact, dtype=float), u.shape)
    if not np.all(np.isfinite(exact)):
        raise ValueError("exact must contain only finite values.")
    return float(np.max(np.abs(u - exact)))


def fourier_amplification(n, eps, dt, k, method, delta=1e-8):
    """Measure how much one step multiplies the Fourier mode k about u = 1.

    We start from U_j = 1 + delta * cos(2*pi*k*x_j), take ONE time step,
    and use the FFT to read off the size of mode k before and after.
    The returned ratio G (with its sign) can be compared with linear theory.
    """
    x, _ = make_grid(n)
    perturbation = delta * np.cos(2 * np.pi * k * x)
    take_step = make_time_stepper(n, eps, dt, method)
    new_u = take_step(1.0 + perturbation)

    before = np.fft.fft(perturbation)[k].real
    after = np.fft.fft(new_u - 1.0)[k].real
    return float(after / before)


def predicted_amplification(n, eps, dt, k, method):
    """Linear-theory amplification factor G_k about u = +-1 (where f' = -2).

    explicit:      G_k = 1 - dt * (q_k + 2)
    semi-implicit: G_k = (1 - 2 dt) / (1 + dt * q_k)
    with q_k = 4 eps^2 / h^2 * sin^2(pi k / n), so -q_k is a diffusion eigenvalue.
    """
    _, h = make_grid(n)
    q_k = 4 * eps**2 / h**2 * np.sin(np.pi * k / n) ** 2
    if method == "explicit":
        return 1 - dt * (q_k + 2)
    return (1 - 2 * dt) / (1 + dt * q_k)


# ---------------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------------

def check_source(source, n):
    """A source must be one number or one value per grid point."""
    source = np.asarray(source, dtype=float)
    if source.ndim != 0 and source.shape != (n,):
        raise ValueError(
            f"source must be a scalar or a one-dimensional array of length {n}."
        )
    return source


def make_time_stepper(n, eps, dt, method):
    """Return a function take_step(u, source) that advances u by one step dt."""
    n = check_grid_size(n)
    check_positive(eps, "eps")
    check_positive(dt, "dt")
    if method not in METHODS:
        raise ValueError(f"Unknown time method: {method}")

    diffusion = eps**2 * laplacian_matrix(n)

    if method == "semi-implicit":
        # The matrix (I - dt * diffusion) is the same on every step,
        # so we factor it once here and reuse the factorization each step.
        system_matrix = identity(n, format="csc") - dt * diffusion
        solver = splu(system_matrix.tocsc())

    def take_step(u, source=0.0):
        u = np.asarray(u, dtype=float)
        if u.shape != (n,):
            raise ValueError(f"u must be a one-dimensional array of length {n}.")
        source = check_source(source, n)

        if method == "explicit":
            return u + dt * (diffusion @ u + reaction(u) + source)

        # Semi-implicit: solve (I - dt * diffusion) u_new = right_hand_side.
        right_hand_side = u + dt * (reaction(u) + source)
        return solver.solve(right_hand_side)

    return take_step


@dataclass
class SimulationResult:
    """Everything recorded during one call to run_simulation."""

    final_u: np.ndarray        # solution at the last time reached
    dt: float                  # the time step actually used
    time_reached: float        # final time if completed, earlier if stopped
    completed: bool            # True if the run reached the final time
    escaped: bool              # True if max|u| ever went above ESCAPE_LIMIT
    max_abs_u: float           # the largest |u| seen during the run
    times: np.ndarray          # times where energy was recorded (may be empty)
    energies: np.ndarray       # the energy at those times (may be empty)
    snapshots: dict = field(default_factory=dict)  # {time: copy of u}


def run_simulation(
    initial_u,
    eps,
    final_time,
    num_steps,
    method,
    source=None,
    record_energy=False,
    snapshot_steps=(),
):
    """Take num_steps equal time steps from t = 0 to t = final_time.

    Arguments
    ---------
    initial_u      : starting values on the grid (at least 3 points)
    eps            : interface-width parameter epsilon
    final_time     : the time to stop at
    num_steps      : how many equal steps to take (dt = final_time / num_steps)
    method         : "explicit" or "semi-implicit"
    source         : optional function source(t) giving forcing at time t
    record_energy  : if True, store the energy after every step
    snapshot_steps : step numbers (0 to num_steps) at which to save a copy of u

    Safety guards: the run is marked "escaped" if max|u| goes above 2, and it
    is stopped early if max|u| goes above 10 or a value becomes inf/NaN.
    """
    if not is_whole_number(num_steps) or num_steps < 1:
        raise ValueError("nsteps must be a positive integer.")
    check_positive(final_time, "final_time")

    u = to_vector(initial_u, "initial", min_size=3).copy()

    for step in snapshot_steps:
        if not is_whole_number(step) or step < 0 or step > num_steps:
            raise ValueError(
                "snapshot_steps must contain integer step indices from 0 to nsteps."
            )

    dt = final_time / num_steps
    take_step = make_time_stepper(len(u), eps, dt, method)

    # Lists that fill up as the run goes.
    times = []
    energies = []
    if record_energy:
        times.append(0.0)
        energies.append(discrete_energy(u, eps))

    snapshots = {}
    if 0 in snapshot_steps:
        snapshots[0.0] = u.copy()

    # Check the starting values against the safety limits.
    max_abs_u = float(np.max(np.abs(u)))
    escaped = max_abs_u > ESCAPE_LIMIT
    completed = max_abs_u <= STOP_LIMIT
    time_reached = 0.0

    if completed:  # only start stepping if the initial data is not too large
        for step in range(1, num_steps + 1):
            old_time = (step - 1) * dt
            if source is None:
                forcing = 0.0
            else:
                forcing = source(old_time)

            # Overflow warnings are expected for unstable runs; we detect the
            # resulting inf/NaN values ourselves just below.
            with np.errstate(over="ignore", invalid="ignore"):
                new_u = take_step(u, forcing)

            largest = float(np.max(np.abs(new_u)))

            # Stop straight away if the numbers blew up to inf or NaN.
            if not np.isfinite(largest):
                escaped = True
                completed = False
                max_abs_u = np.inf
                break

            u = new_u
            time_reached = step * dt
            max_abs_u = max(max_abs_u, largest)
            if largest > ESCAPE_LIMIT:
                escaped = True

            if record_energy:
                times.append(time_reached)
                energies.append(discrete_energy(u, eps))

            if step in snapshot_steps:
                snapshots[time_reached] = u.copy()

            # Stop early if the solution has grown far too large.
            if largest > STOP_LIMIT:
                completed = False
                break

    return SimulationResult(
        final_u=u,
        dt=dt,
        time_reached=time_reached,
        completed=completed,
        escaped=escaped,
        max_abs_u=max_abs_u,
        times=np.asarray(times),
        energies=np.asarray(energies),
        snapshots=snapshots,
    )


# ---------------------------------------------------------------------------
# Exact and manufactured solutions used for testing
# ---------------------------------------------------------------------------

def exact_uniform_solution(a, t):
    """Exact solution of u' = u - u^3 with u(0) = a.

    Formula: u(t) = a / sqrt(a^2 + (1 - a^2) * exp(-2t)).

    The two branches below are the same formula rearranged so that it stays
    accurate (no overflow or cancellation) for both small and large |a|.
    np.expm1(z) computes exp(z) - 1 accurately when z is small.
    """
    if not np.isfinite(a):
        raise ValueError("a must be finite.")
    if not np.isfinite(t) or t < 0:
        raise ValueError("t must be finite and nonnegative.")
    if t == 0:
        return float(a)
    if a == 0:
        return 0.0

    decay = np.exp(-2 * t)
    one_minus_decay = -np.expm1(-2 * t)      # equals 1 - exp(-2t)

    if abs(a) >= 1:
        # Divide top and bottom by a: u = sign(a) / sqrt((1 - decay) + decay/a^2)
        bottom_squared = one_minus_decay + decay * (1 / a) ** 2
        result = np.copysign(1 / np.sqrt(bottom_squared), a)
    else:
        bottom_squared = a**2 * one_minus_decay + decay
        result = a / np.sqrt(bottom_squared)

    return float(result)


def manufactured_solution(x, t):
    """A smooth, chosen solution w(x, t) = 0.4 * exp(-t) * sin(2*pi*x)."""
    return 0.4 * np.exp(-t) * np.sin(2 * np.pi * x)


def manufactured_source(x, eps, laplacian=None):
    """Return a function source(t) that makes w(x, t) an exact solution.

    We need f = w_t - eps^2 * w_xx - R(w), with w_t = -w.

    * laplacian=None  -> use the exact second derivative w_xx = -(2*pi)^2 * w.
                         Then w solves the forced PDE (used for the space test).
    * laplacian=D     -> use the grid's second-difference matrix D @ w instead.
                         Then w solves the forced grid ODE exactly, so there is
                         no spatial error at all (used for the time test).
    """
    check_positive(eps, "eps")
    x = to_vector(x, "x")
    if laplacian is not None and laplacian.shape != (len(x), len(x)):
        raise ValueError("laplacian must have one row and column per grid point.")

    def source(t):
        w = manufactured_solution(x, t)
        w_t = -w
        if laplacian is None:
            w_xx = -(2 * np.pi) ** 2 * w
        else:
            w_xx = laplacian @ w
        return w_t - eps**2 * w_xx - reaction(w)

    return source


def smooth_initial_profile(x):
    """The smooth starting profile used in the nonlinear studies."""
    first_wave = 0.85 * np.sin(2 * np.pi * x)
    second_wave = 0.10 * np.cos(4 * np.pi * x)
    return first_wave + second_wave


# ---------------------------------------------------------------------------
# Stability limits and energy checks
# ---------------------------------------------------------------------------

def explicit_time_step_limits(n, eps):
    """Return (diffusion_only_limit, diffusion_plus_reaction_limit) for explicit Euler.

    The largest diffusion eigenvalue is q_max = 4 eps^2 / h^2 * sin^2(pi*(n//2)/n),
    which works for both odd and even n. Near u = +-1 the reaction adds -2, so:

        diffusion only:          dt <= 2 / q_max
        diffusion + reaction:    dt <= 2 / (q_max + 2)
    """
    n = check_grid_size(n)
    check_positive(eps, "eps")
    _, h = make_grid(n)

    largest_eigenvalue = 4 * eps**2 * np.sin(np.pi * (n // 2) / n) ** 2 / h**2
    diffusion_limit = 2 / largest_eigenvalue
    combined_limit = 2 / (largest_eigenvalue + 2)
    return float(diffusion_limit), float(combined_limit)


def count_energy_rises(energies):
    """Count the steps where energy went UP by more than roundoff.

    For the unforced equation the true energy never increases, so any rise
    bigger than a tiny tolerance is a warning sign.
    """
    energies = to_vector(energies, "energies", min_size=0)
    old_values = energies[:-1]
    changes = np.diff(energies)                      # energies[k+1] - energies[k]
    tolerance = 1e-12 * np.maximum(1.0, np.abs(old_values))
    return int(np.count_nonzero(changes > tolerance))
