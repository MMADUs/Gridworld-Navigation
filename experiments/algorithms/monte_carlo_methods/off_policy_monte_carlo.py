import numpy as np

from environment.gridworld import GridWorld
from algorithms.policy_value_iteration.policy_iteration import policy_iteration
from algorithms.monte_carlo_methods.off_policy_monte_carlo import (
    ordinary_importance_sampling,
    weighted_importance_sampling,
)


def off_policy_experiment():
    env = GridWorld(max_steps=1000)

    # target policy
    target_policy, _, _ = policy_iteration(env)

    n_actions = len(env.actions)

    # generate one episode using the random behavior policy
    curr_pos = env.reset()
    trajectory = []

    while True:
        action = np.random.randint(n_actions)

        next_pos, reward, is_done = env.step(action)

        trajectory.append((curr_pos, action, reward))
        curr_pos = next_pos

        if is_done:
            break

    print("Episode length:", len(trajectory))
    print("Reached goal:", curr_pos == env.goal_pos)

    # calculate importance ratios backwards
    rho = 1.0
    ratios = []

    for state, action, reward in reversed(trajectory):
        target_action = target_policy[state]

        if action == target_action:
            rho *= n_actions
        else:
            rho = 0.0

        ratios.append(rho)

    ratios.reverse()

    print("\nfirst 20 trajectory steps:")
    for i, ((state, action, reward), ratio) in enumerate(zip(trajectory, ratios)):
        print(
            f"t={i:3d} | state={state} | "
            f"action={action} | reward={reward:3d} | "
            f"rho={ratio}"
        )

        if i == 19:
            break


def on_policy_experiment():
    env = GridWorld(max_steps=1000)

    # target policy
    target_policy, _, _ = policy_iteration(env)

    n_actions = len(env.actions)

    # generate one episode using the random behavior policy
    curr_pos = env.reset()
    trajectory = []

    while True:
        action = target_policy[curr_pos]

        next_pos, reward, is_done = env.step(action)

        trajectory.append((curr_pos, action, reward))
        curr_pos = next_pos

        if is_done:
            break

    print("Episode length:", len(trajectory))
    print("Reached goal:", curr_pos == env.goal_pos)

    # calculate importance ratios backwards
    rho = 1.0
    ratios = []

    for state, action, reward in reversed(trajectory):
        target_action = target_policy[state]

        target_prob = 1.0 if action == target_action else 0.0

        # Behavior policy is also the target policy
        behavior_prob = target_prob

        rho *= target_prob / behavior_prob
        ratios.append(rho)

    ratios.reverse()

    print("\nfirst 20 trajectory steps:")
    for i, ((state, action, reward), ratio) in enumerate(zip(trajectory, ratios)):
        print(
            f"t={i:3d} | state={state} | "
            f"action={action} | reward={reward:3d} | "
            f"rho={ratio}"
        )

        if i == 19:
            break


def ordinary_importance_sampling_experiment():
    env = GridWorld(max_steps=1000)

    target_policy, dp_values, _ = policy_iteration(env)

    mc_values, counts = ordinary_importance_sampling(
        env, target_policy, num_episodes=50_000, gamma=0.9
    )

    print("\nDP target-policy values:")
    print(np.round(dp_values, 2))

    print("\nordinary importance-sampling values:")
    print(np.round(mc_values, 2))

    print("\nvisit counts:")
    print(counts.astype(int))


def weighted_importance_sampling_experiment():
    env = GridWorld(max_steps=1000)

    target_policy, dp_values, _ = policy_iteration(env)

    weighted_values, weights = weighted_importance_sampling(
        env, target_policy, num_episodes=50_000, gamma=0.9
    )

    print("\nDP target-policy values:")
    print(np.round(dp_values, 2))

    print("\nweighted importance-sampling values:")
    print(np.round(weighted_values, 2))


if __name__ == "__main__":
    # off_policy_experiment()
    # on_policy_experiment()
    # ordinary_importance_sampling_experiment()
    weighted_importance_sampling_experiment()
