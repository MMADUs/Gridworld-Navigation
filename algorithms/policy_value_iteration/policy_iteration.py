import numpy as np

from algorithms.policy_value_iteration.policy_evaluation import evaluate_policy_iter
from algorithms.policy_value_iteration.policy_improvement import improve_policy_iter


def policy_iteration(env, gamma=0.9, theta=1e-6):
    # initialize every state to action 0 (up)
    policy = np.zeros((env.size, env.size), dtype=int)

    iteration = 0

    while True:
        iteration += 1

        values = evaluate_policy_iter(env, policy, gamma=gamma, theta=theta)
        policy, is_policy_stable = improve_policy_iter(env, policy, values, gamma=gamma)

        print(f"policy iteration: {iteration}")

        if is_policy_stable:
            break

    return policy, values, iteration
