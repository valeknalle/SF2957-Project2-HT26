# Part (b) — Q-learning Implementation

## Implementation

The `learn_Q()` function in `RL.py` has been implemented and tested for both state representations:

- S1: `BlackjackEnvExtend`
- S2: `BlackjackEnvBase`

The implementation supports configurable learning rate parameters and both constant and decaying exploration rates.

## Configurable Parameters

| Parameter | Default | Description |
|---|---:|---|
| `n_sims` | Required | Number of training episodes |
| `gamma` | 1 | Discount factor |
| `c` | 1.0 | Learning rate scale |
| `omega` | 0.77 | Learning rate decay exponent |
| `epsilon` | 0.05 | Initial exploration probability |
| `epsilon_decay` | False | Enable state-dependent exploration decay |
| `init_val` | 0.0 | Initial Q-value |

The learning rate is calculated as `alpha = c / (n ** omega)`, where `n` is the visit count of the corresponding state-action pair.

When `epsilon_decay=True`, the exploration probability is calculated as `epsilon / (1 + N(s))`, where `N(s)` is the state visit count.

## Usage Example

```python
import random

from blackjack_extended import BlackjackEnvExtend
from RL import learn_Q

seed = 2026
random.seed(seed)

env = BlackjackEnvExtend(decks=6, seed=seed)
env.action_space.seed(seed)

Q, avg_reward, counts = learn_Q(
    env,
    n_sims=100_000,
    gamma=1,
    c=1.0,
    omega=0.77,
    epsilon=0.05,
    epsilon_decay=False,
    episode_file="q_experiment.csv"
)
```

For S2, use `BlackjackEnvBase` instead.

## Example Results

The example uses 6 decks, 10,000 episodes, seed 2026, constant epsilon = 0.05, c = 1.0, and omega = 0.77.

| Episodes | Q-learning S1 | Q-learning S2 |
|---:|---:|---:|
| 1,000 | -0.20400 | -0.16850 |
| 5,000 | -0.18230 | -0.11650 |
| 10,000 | -0.16155 | -0.09300 |

Run the example with:

```bash
python q_example.py
```

The output CSV files contain two columns: `episode` and `avg_reward`.

## Validation

Four numerical tests have passed, covering terminal updates, non-terminal updates, learning rate calculation, and repeated state-action visits.

```bash
python test_q_learning.py
```

## Notes for Part (c)

- Both S1 and S2 use the same Q-learning implementation.
- Learning rate and exploration parameters can be changed without modifying `RL.py`.
- Recommended initial search ranges: 0 < c ≤ 1 and 0 ≤ omega < 1.
- The example results are cumulative training rewards, not independent greedy-policy evaluation results.
- Longer training runs and multiple random seeds are recommended for the final comparison.
