# Accuracy, Stability, and Energy Decay for the 1D Allen–Cahn Equation

MATH 6201 final project (Wasif Azraf).

This project solves the one-dimensional Allen–Cahn equation

```
du/dt = eps^2 * d2u/dx2 + u - u^3,    0 <= x < 1,   periodic boundaries
```

and compares two first-order time-stepping methods:

* **Explicit Euler**: diffusion and reaction both use the old values.
* **Semi-implicit Euler**: diffusion uses the new values (one sparse linear
  solve per step), reaction uses the old values.

The question is how much the implicit diffusion extends the usable time step,
and whether the larger steps still give accurate answers and decreasing
discrete energy.

The full plan is in the [project proposal](<Final Project Proposal(MATH6201).pdf>) and the
progress so far in the [check-in report](<Project Check-In.pdf>).

![Figure 1: verification (convergence and Fourier amplification tests)](figure1_verification.png)

![Figure 2: nonlinear study (time-step sweep, energy, profiles, grid sensitivity)](figure2_nonlinear.png)

## Project files

| File | What it does |
|---|---|
| `allen_cahn.py` | The solver library: grid, second-difference matrix, both time-stepping methods, energy, L² and max-norm errors, exact/manufactured solutions, stability limits, Fourier amplification test. |
| `allen_cahn_study.ipynb` | The main study: verification tests, convergence orders, Fourier stability test, nonlinear time-step sweep, sensitivity to ε and grid, and the report figures. |
| `allen_cahn_grid_check.py` | Spatial refinement check of the nonlinear runs on N = 256, 512, 1024 grids. |
| `allen_cahn_timing.py` | Checks the stencil and one step of each method against hand-written formulas, and times each update. |
| `tests/test_allen_cahn.py` | Fast automated tests (pytest), including the numbers reported in the check-in. |
| `figure1_verification.png` / `.svg` | Report Figure 1 (verification), written by the notebook. |
| `figure2_nonlinear.png` / `.svg` | Report Figure 2 (nonlinear study), written by the notebook. |
| `requirements.txt` | Python packages needed. |
| `Final Project Proposal(MATH6201).pdf` | The original project proposal. |
| `Project Check-In.pdf` | The November progress check-in. |

## Setup

You need Python 3.10 or newer.

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install -r requirements.txt
```

## How to run

Run every command from the project folder.

```bash
# 1. Fast automated tests (under a second)
python -m pytest

# 2. The full study notebook, interactively
jupyter notebook allen_cahn_study.ipynb      # then "Run All"

#    ...or run it from the command line (about 20 seconds);
#    this also rewrites the figure1_* and figure2_* image files
jupyter nbconvert --to notebook --execute allen_cahn_study.ipynb --inplace

# 3. Spatial refinement check (about 5 seconds)
python allen_cahn_grid_check.py

# 4. Stencil check and timing of the two updates (a few seconds)
python allen_cahn_timing.py
```

## Main results

Reproduced by the notebook (all numbers are deterministic except timings):

* **Equilibria** `u = -1, 0, +1`: drift 0 (explicit) and at most 1.78e-15 (semi-implicit).
* **Uniform ODE test** (`u(0) = 0.35`, `T = 1`): both methods are first order;
  finest observed order 1.009.
* **Manufactured solution**: spatial order 2.09 (explicit) and 2.04
  (semi-implicit) on the finest pair; temporal order 1.00 for both.
* **Fourier test** about `u = 1` (N = 64, ε = 0.04, δ = 1e-8, modes k = 0 to N/2):
  the FFT-measured one-step amplification matches linear theory to 1.5e-7.
  Explicit Euler's highest mode grows past `Δt = h²/(2ε² + h²)`; semi-implicit
  Euler damps every k ≠ 0 mode, but the uniform mode changes sign at `Δt = 1/2`
  and grows in size past `Δt = 1`.
* **Nonlinear test** (N = 256, ε = 0.04, T = 1.2):

  | Method | Δt / limit | Energy rises | Time reached | Outcome |
  |---|---|---|---|---|
  | Explicit Euler | 0.700 | 0 | 1.200 | Completed |
  | Explicit Euler | 1.297 | 19 | 0.215 | Stopped |
  | Semi-implicit Euler | 0.700 | 0 | 1.200 | Completed |
  | Semi-implicit Euler | 1.297 | 0 | 1.200 | Completed |

* **Grid sensitivity**: for ε = 0.02, 0.04, 0.08 the difference from an
  N = 1024 solution falls by about 4 per grid doubling from N = 32 to 512
  (L² and max norm), and the grid check's N vs 2N gap ratio is 4.00.

## Notes on the safety guards

A run is marked **escaped** if `max|u|` goes above 2 and is **stopped** if
`max|u|` goes above 10 or a value becomes infinite/NaN. These limits are
diagnostics, not stability theorems: a bounded run can still be inaccurate.
