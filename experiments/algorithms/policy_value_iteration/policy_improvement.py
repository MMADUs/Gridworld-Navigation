import numpy as np

from environment.gridworld import GridWorld
from algorithms.policy_value_iteration.policy_evaluation import evaluate_policy_once
from algorithms.policy_value_iteration.policy_improvement import improve_policy_once

if __name__ == "__main__":
    env = GridWorld(size=5)

    values = evaluate_policy_once(env, gamma=0.9, theta=1e-6)
    policy = improve_policy_once(env, values, gamma=0.9)

    arrows = {
        0: "^",
        1: "v",
        2: "<",
        3: ">",
    }

    print("improved policy:\n")

    for row in range(env.size):
        for col in range(env.size):
            state = (row, col)

            if state == env.goal_pos:
                print("G", end="  ")
            else:
                action = policy[state]
                print(arrows[action], end="  ")

        print()

    print("\nState values:")
    print(np.round(values, 2))
