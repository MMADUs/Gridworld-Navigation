import numpy as np

from environment.gridworld import GridWorld
from algorithms.policy_value_iteration.policy_iteration import policy_iteration

if __name__ == "__main__":
    env = GridWorld(size=5)

    policy, values, iterations = policy_iteration(env, gamma=0.9, theta=1e-6)

    arrows = {
        0: "^",
        1: "v",
        2: "<",
        3: ">",
    }

    print("\noptimal policy:\n")

    for row in range(env.size):
        for col in range(env.size):
            state = (row, col)

            if state == env.goal_pos:
                print("G", end="  ")
            else:
                print(arrows[policy[state]], end="  ")

        print()

    print("\noptimal state values:")
    print(np.round(values, 2))

    print("\ntotal policy iterations:", iterations)
