"""Run Q-learning examples for Part (b)."""

import csv
import random
from pathlib import Path

from blackjack_extended import BlackjackEnvExtend
from blackjack_base import BlackjackEnvBase
from RL import learn_Q


if __name__ == "__main__":

    # Experimental settings
    seed = 2026
    decks = 6
    episodes = 10_000

    gamma = 1
    epsilon = 0.05
    omega = 0.77
    c = 1.0
    epsilon_decay = False

    environments = {
        "S1": BlackjackEnvExtend,
        "S2": BlackjackEnvBase
    }

    for state_space, env_class in environments.items():

        print(
            f"\nQ-learning on {state_space} | "
            f"{decks} decks | seed {seed} | "
            f"epsilon {epsilon} | omega {omega}"
        )

        # Reproducibility
        random.seed(seed)
        env = env_class(decks=decks, seed=seed)
        env.action_space.seed(seed)

        # Output path
        log_path = (
            Path(__file__).resolve().parent
            / "data"
            / f"q_example_{state_space}_{decks}_decks_seed_{seed}.csv"
        )

        log_path.parent.mkdir(exist_ok=True)

        # Train Q-learning agent
        Q, avg_reward, counts = learn_Q(
            env,
            episodes,
            gamma=gamma,
            omega=omega,
            epsilon=epsilon,
            init_val=0.0,
            episode_file=str(log_path),
            c=c,
            epsilon_decay=epsilon_decay
        )

        # Read training results
        with log_path.open(newline="") as log_file:
            rewards = {
                int(row["episode"]): float(row["avg_reward"])
                for row in csv.DictReader(log_file)
            }

        # Checkpoint summary
        baseline = rewards[1_000]

        print("\n Hands | Mean reward | Change vs. 1,000 hands")

        for checkpoint in (1_000, 5_000, episodes):

            mean_reward = rewards[checkpoint]

            print(
                f"{checkpoint:>6,} | "
                f"{mean_reward:>+11.5f} | "
                f"{mean_reward - baseline:+.5f}"
            )

        print(f"\nVisited states: {len(Q)}")
        print(f"Final average reward: {avg_reward:.5f}")
        print(f"CSV: {log_path}")