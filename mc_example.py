"""Run one Monte Carlo example for Part (a).
"""

import csv
import random
from pathlib import Path

from blackjack_extended import BlackjackEnvExtend
from RL import learn_MC


if __name__ == "__main__":
    seed = 2026
    decks = 6
    episodes = 10_000
    epsilon = 0.05

    print(f"Monte Carlo on S1 | {decks} decks | seed {seed} | epsilon {epsilon}")
    random.seed(seed)
    env = BlackjackEnvExtend(decks=decks, seed=seed)
    env.action_space.seed(seed)

    log_path = Path(__file__).resolve().parent / "data" / "mc_example_6_decks_seed_2026.csv"
    log_path.parent.mkdir(exist_ok=True)

    learn_MC(
        env,
        episodes,
        gamma=1,
        epsilon=epsilon,
        init_val=0.0,
        episode_file=str(log_path),
    )

    with log_path.open(newline="") as log_file:
        rewards = {
            int(row["episode"]): float(row["avg_reward"])
            for row in csv.DictReader(log_file)
        }

    baseline = rewards[1_000]
    print("\n Hands | Mean reward | Change vs. 1,000 hands")
    for checkpoint in (1_000, 5_000, episodes):
        mean_reward = rewards[checkpoint]
        print(f"{checkpoint:>6,} | {mean_reward:>+11.5f} | {mean_reward - baseline:+.5f}")

    print(f"\nCSV: {log_path}")
