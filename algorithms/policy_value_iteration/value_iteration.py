
import numpy as np


def value_iteration(env, gamma=0.9, theta=1e-6):
    state_values = np.zeros((env.size, env.size))
    iteration = 0

    while True:
        iteration += 1

        new_state_values = state_values.copy()
        delta = 0.0

        for row in range(env.size):
            for col in range(env.size):
                curr_pos = (row, col)

                if curr_pos == env.goal_pos:
                    continue

                action_values = []

                for action in env.actions:
                    next_pos, reward, is_done = env.do_transition(curr_pos, action)

                    future_value = 0.0 if is_done else gamma * state_values[next_pos]

                    action_value = reward + future_value
                    action_values.append(action_value)

                new_state_values[curr_pos] = max(action_values)
                delta = max(delta, abs(new_state_values[curr_pos] - state_values[curr_pos]))

        state_values = new_state_values

        if delta < theta:
            break

    # extract the greedy policy from the converged values
    policy = np.zeros((env.size, env.size), dtype=int)

    for row in range(env.size):
        for col in range(env.size):
            curr_pos = (row, col)

            if curr_pos == env.goal_pos:
                continue

            action_values = []

            for action in env.actions:
                next_pos, reward, is_done = env.do_transition(curr_pos, action)

                future_value = 0.0 if is_done else gamma * state_values[next_pos]
                action_value = reward + future_value
                action_values.append(action_value)

            policy[curr_pos] = np.argmax(action_values)

    return policy, state_values, iteration
