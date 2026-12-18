import numpy as np


class MaximizationBiasEnv:
    def __init__(self):
        self.state = 0
        self.n_actions = {0: 2, 1: 10}

    def reset(self):
        self.state = 0
        return self.state

    def step(self, action):
        # State A
        if self.state == 0:
            if action == 0:
                self.state = 1
                return self.state, 0.0, False

            self.state = 2
            return self.state, 0.0, True

        # State B
        if self.state == 1:
            reward = np.random.normal(-0.1, 1.0)

            self.state = 2
            return self.state, reward, True

        raise RuntimeError("Episode already terminated")
