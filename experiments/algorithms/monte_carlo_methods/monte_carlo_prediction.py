import numpy as np

from environment.gridworld import GridWorld
from algorithms.monte_carlo_methods.monte_carlo import visit_mc_prediction

if __name__ == "__main__":
    env = GridWorld(max_steps=1000)

    first_values, first_counts = visit_mc_prediction(env, first_visit=True, num_episodes=10_000, gamma=0.9)
    every_values, every_counts = visit_mc_prediction(env, first_visit=False, num_episodes=10_000, gamma=0.9)

    print("first-visit MC:")
    print(np.round(first_values, 2))

    print("\nevery-visit MC:")
    print(np.round(every_values, 2))

    print("\nfirst-visit counts:")
    print(first_counts.astype(int))

    print("\nevery-visit counts:")
    print(every_counts.astype(int))
