"""Basic numerical tests for Q-learning."""

from collections import defaultdict

import numpy as np
from RL import learn_Q


class MockActionSpace:
    n = 2

    def sample(self):
        return 0


class MockEnv:
    def __init__(self, terminal=True):
        self.action_space = MockActionSpace()
        self.terminal = terminal

    def reset(self):
        self.state = "s"
        return self.state

    def step(self, action):
        if self.terminal:
            return "terminal", -1.0, True, {}

        if self.state == "s":
            self.state = "s2"
            return "s2", 0.0, False, {}

        return "terminal", 0.0, True, {}


# Test 1: Terminal state update
Q_init = defaultdict(lambda: np.zeros(2))
Q_init["s"] = np.array([0.4, 0.0])
Q_init["terminal"] = np.array([10.0, 10.0])

Q, _, _ = learn_Q(
    MockEnv(terminal=True),
    n_sims=1,
    epsilon=0,
    c=0.5,
    Q_init=Q_init
)

assert np.isclose(Q["s"][0], -0.3)
print("Test 1 passed: Terminal update")


# Test 2: Non-terminal state update
Q_init = defaultdict(lambda: np.zeros(2))
Q_init["s"] = np.array([0.2, 0.0])
Q_init["s2"] = np.array([0.6, 0.3])

Q, _, _ = learn_Q(
    MockEnv(terminal=False),
    n_sims=1,
    epsilon=0,
    c=0.5,
    Q_init=Q_init
)

assert np.isclose(Q["s"][0], 0.4)
print("Test 2 passed: Non-terminal update")


# Test 3: Learning rate decay
Q_init = defaultdict(lambda: np.zeros(2))

Q, _, counts = learn_Q(
    MockEnv(terminal=True),
    n_sims=2,
    epsilon=0,
    c=0.5,
    omega=0.77,
    Q_init=Q_init
)

# Both actions have reward -1.
# Use the actual visit counts to verify the updates.
for action in range(2):
    expected = 0.0

    for n in range(1, counts["s"][action] + 1):
        alpha = 0.5 / (n ** 0.77)
        expected += alpha * (-1.0 - expected)

    assert np.isclose(Q["s"][action], expected)

print("Test 3 passed: Learning rate decay")

# Force repeated visits to the same action to test n > 1.
Q_init = defaultdict(lambda: np.zeros(2))
Q_init["s"] = np.array([0.0, -2.0])

Q, _, counts = learn_Q(
    MockEnv(terminal=True),
    n_sims=2,
    epsilon=0,
    c=0.5,
    omega=0.77,
    Q_init=Q_init
)

expected = -0.5 + (0.5 / 2**0.77) * (-1 + 0.5)

assert counts["s"][0] == 2
assert np.isclose(Q["s"][0], expected)
print("Test 4 passed: Repeated state-action visits")

print("\nAll numerical tests passed.")