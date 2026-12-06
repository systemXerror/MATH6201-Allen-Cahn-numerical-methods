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

![Summary figure: convergence, stability probe, time-step sweep, energy histories and solution profiles](allen_cahn_report_figures.png)

## Project files

| File | What it does |
|---|---|
| `allen_cahn.py` | The solver library: grid, second-difference matrix, both time-stepping methods, energy, error measure, exact/manufactured solutions, stability limits. |
| `allen_cahn_study.ipynb` | The main study: verification tests, convergence orders, stability probe, nonlinear time-step sweep, and the one-page figure sheet. |
| `allen_cahn_grid_check.py` | Spatial refinement check of the nonlinear runs on N = 256, 512, 1024 grids. |
| `allen_cahn_timing.py` | Checks the stencil and one step of each method against hand-written formulas, and times each update. |
| `tests/test_allen_cahn.py` | Fast automated tests (pytest), including the numbers reported in the check-in. |
| `allen_cahn_report_figures.png` / `.svg` | The figure sheet written by the last notebook cell. |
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

#    ...or run it from the command line (about 15 seconds);
#    this also rewrites allen_cahn_report_figures.png and .svg
jupyter nbconvert --to notebook --execute allen_cahn_study.ipynb --inplace

# 3. Spatial refinement check (about 5 seconds)
python allen_cahn_grid_check.py

# 4. Stencil check and timing of the two updates (a few seconds)
python allen_cahn_timing.py
```

## Main results

Reproduced by the notebook (all numbers are deterministic except timings):

* **Equilibria** `u = ±1`: drift 0 (explicit) and at most 1.78e-15 (semi-implicit).
* **Uniform ODE test** (`u(0) = 0.35`, `T = 1`): both methods are first order;
  finest observed order 1.009.
* **Manufactured solution**: spatial order 2.09 (explicit) and 2.04
  (semi-implicit) on the finest pair; temporal order 1.00 for both.
* **Highest-mode probe** near `u = 1`: measured amplification matches the
  Fourier prediction; explicit Euler grows past `Δt = 2/(q_max + 2)`,
  semi-implicit Euler damps the mode, but a uniform perturbation still grows
  at `Δt = 1.2` (reaction limit `Δt ≤ 1`).
* **Nonlinear test** (N = 256, ε = 0.04, T = 1.2):

  | Method | Δt / limit | Energy rises | Time reached | Outcome |
  |---|---|---|---|---|
  | Explicit Euler | 0.700 | 0 | 1.200 | Completed |
  | Explicit Euler | 1.297 | 19 | 0.215 | Stopped |
  | Semi-implicit Euler | 0.700 | 0 | 1.200 | Completed |
  | Semi-implicit Euler | 1.297 | 0 | 1.200 | Completed |

* **Grid check**: the N vs 2N gap shrinks by a factor of 4.00 for
  ε = 0.02, 0.04, 0.08, confirming second-order spatial convergence in the
  nonlinear runs.

## Notes on the safety guards

A run is marked **escaped** if `max|u|` goes above 2 and is **stopped** if
`max|u|` goes above 10 or a value becomes infinite/NaN. These limits are
diagnostics, not stability theorems: a bounded run can still be inaccurate.
