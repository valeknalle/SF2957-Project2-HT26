import random
from blackjack_base import BlackjackEnvBase
from blackjack_extended import BlackjackEnvExtend
import RL as rl
import pandas as pd
import matplotlib.pyplot as plt
import pathlib
import math


# EPISODES = 200_000
EPISODES = 1_000_000
SEED = 1
SPACES = {"S1": BlackjackEnvExtend, "S2": BlackjackEnvBase}
DECKS = [1, 2, 6, 8, math.inf]

BEST = {"S1": {"c": 0.1, "omega": 0.6}, "S2": {"c": 0.1, "omega": 0.5}}

pathlib.Path("data").mkdir(exist_ok=True)
pathlib.Path("figures").mkdir(exist_ok=True)


def train(
    method: str,
    space: str,
    decks: float,
    c: float = 1.0,
    omega: float = 0.77,
    epsilon: float = 0.05,
    decay: bool = False,
    log: str | None = None,
) -> tuple[dict, float]:
    random.seed(SEED)
    env = SPACES[space](decks=decks, seed=SEED)
    env.action_space.seed(SEED)

    if method == "MC":
        q, avg, _ = rl.learn_MC(env, EPISODES, epsilon=epsilon, episode_file=log)
    elif method == "Q":
        q, avg, _ = rl.learn_Q(
            env,
            EPISODES,
            c=c,
            omega=omega,
            epsilon=epsilon,
            epsilon_decay=decay,
            episode_file=log,
        )
    else:
        raise RuntimeError(f"Unknown method: {method}")

    return q, avg


def plot(files: dict[str, str], title: str, out: str) -> None:
    for label, path in files.items():
        df = pd.read_csv(path)
        plt.plot(df["episode"], df["avg_reward"], label=label)
    plt.xlabel("episode")
    plt.ylabel("average reward")
    plt.title(title)
    plt.legend()
    plt.savefig(out, bbox_inches="tight")
    plt.close()


def average_reward_vs_omega():
    omegas = [0.0, 0.3, 0.5, 0.6, 0.77, 0.9]
    cs = [0.1, 0.5, 1.0]
    for space in SPACES:
        for c in cs:
            scores = [train("Q", space, 6, c=c, omega=omega)[1] for omega in omegas]
            plt.plot(omegas, scores, marker="o", label=f"c = {c}")
        plt.xlabel("omega")
        plt.ylabel("average reward")
        plt.title(f"Q-learning {space}, 6 decks")
        plt.legend()
        plt.savefig(f"figures/lr_{space}.png", bbox_inches="tight")
        plt.close()


def constant_vs_decaying_epsilon():
    for space in SPACES:
        decay_log_file = f"data/epsilon_{space}_decay.csv"
        train("Q", space, 6, decay=True, log=decay_log_file, **BEST[space])

        constant_log_file = f"data/epsilon_{space}_constant.csv"
        train("Q", space, 6, decay=False, log=constant_log_file, **BEST[space])
        plot(
            {
                "decaying epsilon": decay_log_file,
                "constant epsilon": constant_log_file,
            },
            f"Q-learning {space}, 6 decks",
            f"figures/epsilon_{space}.png",
        )


def compare_methods():
    settings = [("MC", "S1"), ("Q", "S1"), ("Q", "S2")]
    results: dict[str, list[float]] = {
        method + " " + space: [] for method, space in settings
    }
    for decks in DECKS:
        files = {}
        for method, space in settings:
            log_file = f"data/cmp_{method}_{space}_{decks}.csv"
            name = method + " " + space
            if method == "Q":
                result = train(method, space, decks, log=log_file, **BEST[space])
            else:
                result = train(method, space, decks, log=log_file)

            results[name].append(result[1])
            files[name] = log_file
        plot(files, f"{decks} decks", f"figures/cmp_{decks}.png")

    labels = [str(deck) for deck in DECKS]
    for name, result in results.items():
        plt.plot(labels, result, marker="o", label=name)

    plt.xlabel("decks")
    plt.ylabel("average reward")
    plt.legend()
    plt.savefig("figures/cmp_final.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # average_reward_vs_omega()
    # constant_vs_decaying_epsilon()
    compare_methods()
