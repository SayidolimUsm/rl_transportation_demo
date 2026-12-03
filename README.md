# RL Transportation Demo

A collection of reinforcement learning experiments for grid-based **transportation / delivery / search** tasks. The repository progresses from tabular RL to deep RL and multi-agent PPO, documenting what works, what breaks, and why. New experiments are added as the project evolves.

---

## Table of Contents

- [RL Transportation Demo](#rl-transportation-demo)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [Experiments](#experiments)
  - [Key Findings](#key-findings)
  - [Repository Structure](#repository-structure)
  - [Installation](#installation)
  - [Usage](#usage)
  - [Results](#results)
  - [Future Work](#future-work)
  - [Contributing](#contributing)
  - [License](#license)

---

## Overview

The goal is to test core RL assumptions on a simplified **grid delivery task** (drones / agents must reach one or more goals) before moving to full multi-agent settings. The codebase includes:

- **Tabular methods**: Q-learning, SARSA, Dyna-Q
- **Deep Q-Networks**: DQN, Double DQN
- **Single-agent PPO**
- **Multi-agent PPO**: MAPPO-lite with a centralized critic
- **COMA-style variants**
- **Moving-target scenarios**

Each experiment is self-contained under `src/` and produces logs, plots, and metrics under `results/`.

---

## Experiments

| ID | Directory | Method(s) | Environment | Report |
|----|-----------|-----------|-------------|--------|
| e1 | `src/e1_tb` | Tabular Q-learning, SARSA, Dyna-Q | 7×7 grid, 1–2 drones, static fire (goal) | `e1-3_report.txt` |
| e2 | `src/e2_cnt` | DQN, Double DQN | Continuous 7×7 grid, single agent | `e1-3_report.txt` |
| e3 | `src/e3_ppo` | PPO (single & multi) | Continuous 7×7 grid, 1–2 agents, static goal | `e1-3_report.txt` / `e3+_report.txt` |
| e3+ | `src/e3_ppo` (MAPPO-lite) | MAPPO-lite (centralized critic) | 2 agents, static goal, partial observability | `e3+_report.txt` |
| e4 | `src/e4_coma+` | COMA-style multi-agent | Task-allocation variant | – |
| e5 | `src/e5_moving_target` | MAPPO-lite | 2 agents, **moving target** (falls from top) | `e5_report.txt` |

> **Note:** Experiment numbering follows the order in which the experiments were added. New experiments will be appended to this table.

---

## Key Findings

Findings from the existing reports:

- **Tabular ceiling is informational, not algorithmic.**  
  With symmetric goals, hidden state collapses; adding simple memory (corner-searched flags) lets Q-learning reach ~95% success.
- **Dyna-Q+ failed due to exploration-bonus scaling and evaluation mismatch**, not a bug.
- **Planning accelerates correlated failure in multi-agent settings.** Dyna-Q, the most sophisticated single-agent method, was the least reliable multi-agent method.
- **Coordination emerges by luck, not by learning**; seeds determine whether agents split or duplicate effort.
- **DQN regression was caused by replay-buffer eviction**; a larger buffer + Double DQN reversed the regression but did not raise the ~51% ceiling (credit-assignment limit).
- **MAPPO-lite with static goals achieves high success on some seeds (~94%) but fails when the goal lies outside learned “hotspots”** due to lack of memory and dynamic role assignment.
- **Moving-target environment (e5) becomes nearly trivial** after simplifying target motion (deterministic downward movement, small grid). Future work should add horizontal drift, larger grids, obstacles, etc.

---

## Repository Structure

```text
rl_transportation_demo/
├── src/
│   ├── e1_tb/               # Tabular methods
│   ├── e2_cnt/              # Continuous DQN
│   ├── e3_ppo/              # PPO (single & multi)
│   ├── e4_coma+/            # COMA-style multi-agent
│   └── e5_moving_target/    # MAPPO-lite with moving target
├── results/                 # Logs, plots, checkpoints (auto-generated)
├── e1-3_report.txt          # Summary of experiments 1–3
├── e3+_report.txt           # Summary of experiment 3+ (MAPPO-lite)
├── e5_report.txt            # Summary of experiment 5 (moving target)
└── .gitignore
```

Each experiment folder typically contains:

- `env*.py` – environment definition
- `dqn.py` / `ppo.py` / `train_*.py` – algorithm and training loop
- `evaluate*.py` – evaluation utilities
- `run_*.py` – entry point (where present)

---

## Installation

The code relies on **PyTorch**, **NumPy**, and **Matplotlib** for plotting. Install the dependencies with:

```bash
pip install torch numpy matplotlib
```

> **Note:** No `requirements.txt` is provided yet; feel free to add one if you pin versions.

---

## Usage

Run experiments from their respective directories, or adjust the path to the entry script. Examples:

**Tabular experiment (e1)**

```bash
python src/e1_tb/run.py
```

**Continuous DQN (e2)**

```bash
python src/e2_cnt/train_continuous.py
```

**Single-agent PPO (e3)**

```bash
python src/e3_ppo/train_ppo_single.py
```

**Multi-agent PPO / MAPPO-lite (e3+)**

```bash
python src/e3_ppo/train_ppo_multi.py
```

**Moving-target experiment (e5)**

```bash
python src/e5_moving_target/run_experiment.py
```

Most scripts accept configuration via `config.py` (e.g., `src/e5_moving_target/config.py`). Adjust hyperparameters, seeds, and iteration counts there.

---

## Results

All training histories, evaluation summaries, trajectories, model checkpoints, and plots are saved under:

```text
results/<env_name>/<run_name>/seed<X>/
```

Typical artifacts:

- `training_curves.png`
- `evaluation_metrics.png`
- `trajectory_*.png`
- `history.csv` / `history.json`
- `eval_summary.json`
- `actor_*.pt` / `critic_*.pt`

Refer to the `.txt` reports in the root for a narrative summary of each experiment.

---

## Future Work

The project is designed to grow. Planned and suggested extensions:

- **Moving targets with horizontal drift** beyond the current deterministic fall.
- **Recurrent policies (LSTM/GRU)** to handle partial observability and memory.
- **Larger grids and obstacles** to increase planning difficulty.
- **Tighter capture radius** and **competition** where only the capturing agent receives reward.
- **Multiple simultaneous targets** to test attention and allocation.
- **Curriculum learning** from static corners to arbitrary moving goals.

When adding a new experiment:

1. Create a new folder under `src/` (e.g., `e6_xxx`).
2. Add the environment, training script, and entry point.
3. Run and save results under `results/` using the existing logger utilities.
4. Add a short report (`.txt` or `.md`) describing the setup and findings.
5. Update the **Experiments** table and **Key Findings** section in this README.

---

## Contributing

Contributions are welcome. Please:

- Follow the existing directory and naming conventions.
- Include a report for each new experiment: what was tested, results, and takeaways.
- Update the README table and key-findings list.

---

## License

MIT. Add a `LICENSE` file to the repository if you wish to make this explicit.

---

*This README is a living document; new experiments and findings will be appended as the project evolves.*