
# MH6832 Assignment 1 — Portfolio Optimization in a Binomial Market

## Overview

Portfolio optimization in a finite binomial market using three reinforcement learning methods: Value Iteration, Policy Iteration and First-Visit Monte Carlo Control. All tasks share the same market, wealth grid, portfolio menu and utility function.

## Dependencies

- Python 3.11 or 3.12
- NumPy 2.3.5
- Matplotlib 3.10.8

CPU execution only. No external datasets are required.

## Setup

Download or clone this repository, open a terminal in the repository directory and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Market Configuration

- 10 independent binomial stocks and 1,024 possible weekly outcomes.
- Four portfolios with 340 feasible state-action pairs.
- Wealth grid: 50–149; initial wealth: 100.
- Lower and upper exit boundaries: 50 and 150.
- Risk aversion (alpha): 0.01.
- Discount factor (gamma): 0.95.

The common market, reward function, wealth projection, transition probabilities and simulation environment are implemented in `market.py`.

Validate the market configuration:

```bash
python market.py
```

## Task 1 — Value Iteration

Computes the optimal value function using synchronous Bellman optimality updates, initialized at zero, with a stopping tolerance of 1e-8.

```bash
python task1_value_iteration.py
```

Outputs:
- `outputs/value_iteration.pdf` — Figure 1
- `outputs/value_iteration.png`
- `outputs/task1_results.npz`

## Task 2 — Policy Iteration

Alternates exact policy evaluation and greedy policy improvement until the policy is unchanged. The initial policy selects the largest affordable portfolio. The incumbent action is retained in numerical ties (tolerance 1e-10).

```bash
python task2_policy_iteration.py
```

Outputs:
- `outputs/policy_iteration.pdf` — Figure 2
- `outputs/policy_iteration.png`
- `outputs/table1.csv` — Table 1
- `outputs/task2_results.npz`

The converged policy is compared with Value Iteration using an agreement tolerance of 1e-6.

## Task 3 — First-Visit Monte Carlo Control

Compares three sample-average Monte Carlo control methods:

| Method | Starting distribution | Seed |
|---|---|---:|
| Exploring Starts | Uniform feasible state-action pairs | 42 |
| Epsilon-greedy (0.05) | Initial wealth = 100 | 43 |
| Epsilon-greedy (0.20) | Initial wealth = 100 | 44 |

Experimental settings:

- Initial Q-values: zero.
- Tie rule: first feasible maximizing portfolio.
- Pilot episodes: 200 per method (seeds 100–102).
- Training episodes: 20,000 per method.
- Checkpoints: 100, 500, 1,000, 3,000, 10,000 and 20,000.
- Evaluation: exact frozen-policy evaluation under the known market law.
- Final testing: 3,000 fresh episodes per policy for Exploring Starts and epsilon = 0.20 (seeds 2027 and 2028).

```bash
python task3_monte_carlo.py
```

Outputs:
- `outputs/exploration_sensitivity.pdf` — Figure 3
- `outputs/exploration_sensitivity.png`
- `outputs/mc_checkpoints.csv`
- `outputs/table2.csv` — Table 2
- `outputs/task3_results.npz`

## Reproducing All Results

```bash
python -m pip install -r requirements.txt
python market.py
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

Each task can be executed independently after installing the dependencies. Task 3 computes its policy iteration benchmark internally. All output files are generated automatically in the `outputs/` directory.

## Validation

- Market outcomes: 1,024.
- Feasible state-action pairs: 340.
- Optimal value at initial wealth: approximately 13.08510916.
- Optimal portfolio at initial wealth: C.
- Value Iteration and Policy Iteration agreement: within 1e-6.
- Lower and upper exit fractions sum to 1 for each tested policy.

The generated figures and tables reproduce the numerical experiments reported in the assignment.

## Reference

Sutton, R. S. and Barto, A. G. (2018). Reinforcement Learning: An Introduction, 2nd ed., MIT Press.

## AI Assistance

ChatGPT was used to assist with implementation, debugging, documentation and numerical validation.
