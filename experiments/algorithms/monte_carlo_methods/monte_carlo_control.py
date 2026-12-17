import numpy as np

from environment.gridworld import GridWorld
from algorithms.monte_carlo_methods.monte_carlo_control import mc_control, exploring_starts_mc_control


def epsilon_greedy_mc_control():
    env = GridWorld(max_steps=1000)

    Q, policy, counts = mc_control(env, num_episodes=50_000, gamma=0.9, epsilon=0.1)

    arrows = {
        0: "^",
        1: "v",
        2: "<",
        3: ">",
    }

    print("learned policy:\n")

    for row in range(env.size):
        for col in range(env.size):
            state = (row, col)

            if state == env.goal_pos:
                print("G", end="  ")
            else:
                print(arrows[policy[state]], end="  ")

        print()

    print("\nQ-values at starting state:")
    print(np.round(Q[0, 0], 3))

    print("\naction counts at starting state:")
    print(counts[0, 0])


def greedy_mc_control_with_exploring_start():
    env = GridWorld(max_steps=1000)

    Q, policy, counts = exploring_starts_mc_control(env, num_episodes=50_000, gamma=0.9)

    arrows = {
        0: "^",
        1: "v",
        2: "<",
        3: ">",
    }

    print("MC exploring starts policy:\n")

    for row in range(env.size):
        for col in range(env.size):
            state = (row, col)

            if state == env.goal_pos:
                print("G", end="  ")
            else:
                print(arrows[policy[state]], end="  ")

        print()

    print("\nQ-values at starting state:")
    print(np.round(Q[0, 0], 3))

    print("\nvisit counts at starting state:")
    print(counts[0, 0])


if __name__ == "__main__":
    epsilon_greedy_mc_control()
    greedy_mc_control_with_exploring_start()