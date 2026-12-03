# SF2957 Project 2 – Blackjack Reinforcement Learning

KTH Statistical Machine Learning, HT26.

## Setup

From the repository root:

```sh
python -m pip install -r requirements.txt
mkdir -p figures
```

Once both learning updates in `RL.py` are implemented, run the baseline comparison:

```sh
python run_RL.py
```

## Project files

- `docs/` contains the assignment instructions.
- `RL.py` contains Monte Carlo learning (a) and Q-learning (b).
- `run_RL.py` runs the baseline comparison for part (c). Use `experiments/` for additional experiments and strategy-table code for part (d).
- `report/` holds the group report and the figures included in it.
- `data/` and `figures/` hold local training logs and generated plots.
