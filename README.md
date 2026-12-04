# MH6832 Assignment 1 — Portfolio optimization in a binomial market

## Environment
Python 3.11 or 3.12 recommended. Install the pinned NumPy and Matplotlib dependencies.
Run these commands from the repository root after downloading/cloning it:

```bash
python -m pip install -r requirements.txt
python market.py
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

For small matrix operations, on Linux/macOS optionally run `export OPENBLAS_NUM_THREADS=1` and `export OMP_NUM_THREADS=1` before the commands. Each task can also be run separately after installing dependencies; the scripts create `outputs/` automatically. Task 3 reruns policy iteration internally and does not need saved Task 2 outputs. CPU only; no external data or network access during experiments.

## Files and results
- `market.py`: common 10-stock market, four portfolios, reward/projection, exact transitions, policy evaluation, simulator and validation. Grid 50–149, x0=100, H=150, alpha=.01, gamma=.95.
- `task1_value_iteration.py`: synchronous value iteration from zero (eta=1e-8). Produces `outputs/value_iteration.pdf` and `.png` (Figure 1), plus `task1_results.npz` and final value/portfolio on stdout.
- `task2_policy_iteration.py`: exact policy evaluation via linear solve, largest affordable initial portfolio, keep incumbent in numerical ties (1e-10). Produces `outputs/policy_iteration.pdf` and `.png` (Figure 2), `table1.csv` (Table 1), `task2_results.npz`, and VI agreement checks (1e-6).
- `task3_monte_carlo.py`: first-visit sample-average MC control, uniform feasible-pair exploring starts (seed 42) and fixed epsilon=.05/.20 (seeds 43/44). Initial Q=0; ties first feasible portfolio. 200 pilot episodes per run (seeds 100–102); 20,000 training episodes each; checkpoints 100/500/1000/3000/10000/20000; exact frozen-policy evaluation. Fresh testing from x0: 3,000 episodes each, seeds 2027/2028, ES and epsilon=.20. Produces `outputs/exploration_sensitivity.pdf` and `.png` (Figure 3), `mc_checkpoints.csv`, `table2.csv` (Table 2), and `task3_results.npz`.
- `requirements.txt`: pinned dependencies.

All PDF figure names match the official report template. The CSV files supply the tables/caption details. For deterministic reproduction use the listed seeds, unchanged market parameters and dependency versions. Console output provides validation and pilot results. Numerical roundoff may differ slightly across platforms.

## Validation
1024 outcomes, 340 feasible pairs. VI and PI should agree within 1e-6. Benchmark v(100) approximately 13.08510916, greedy C. Both exit fractions in each Table 2 row must sum to 1. Compare generated figures and CSV values to your report.

## Development and attribution
AI assistance was used to generate the initial implementation and notebook. The submitted work must comply with the course’s academic-integrity and disclosure requirements.
