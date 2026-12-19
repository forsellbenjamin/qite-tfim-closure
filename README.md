# QITE on the transverse-field Ising chain: how large a domain does QITE need?

Code for the CS 198-148 (Quantum Algorithms DeCal, Fall 2026) final project. The report is in `report/main.pdf`
(LaTeX source in `report/main.tex`).

Most of this code and the report text were written by Claude (Anthropic) at the author's direction; see the AI usage statement in the report.

## Contents
- `tfim.py` - core module: matrix-free exact ground state, reduced density matrix, QITE least-squares fit, closure deficit, Qiskit Aer runner, QITE loop, Trotter reference.
- `test_basic.py`, `test_residual.py` - sanity checks (dense vs matrix-free energy, fit residual vs full-state residual).
- `run_deficit.py` - closure-deficit sweep (N=20, g in 1.25..4, D in 2..6, plus dt and N checks) -> `results/deficit.json`.
- `run_qite.py` - QITE on N=6 ring through Qiskit Aer (cross-checked with NumPy) -> `results/qite.json`.
- `run_qite_dt.py` - timestep study (dt = 0.1, 0.05, 0.025; NumPy engine) -> `results/qite_dt.json`.
- `robustness.py` - fit-window sensitivity of the exponent -> `results/robustness.json`.
- `make_figs.py` - figures in `figs/` and `results/summary.json`.

## Reproduce
```
pip install -r requirements.txt
python run_deficit.py      # slow (tens of minutes on 2 cores)
python run_qite.py         # ~9 minutes (Aer)
python run_qite_dt.py      # ~6 minutes
python robustness.py
python make_figs.py
cd report && pdflatex main.tex && pdflatex main.tex
```
Qubit i is site i (Qiskit little-endian). The model is H = -J sum Z_i Z_{i+1} - g sum X_i with J = 1 and periodic boundary conditions.

## Note on layout
This repository is uploaded flat. To run the scripts, put the `.json` files in a `results/` folder and the `fig_*.pdf` files in a `figs/` folder.
`main.tex` is the report source; it expects the three `fig_*.pdf` files next to it.
