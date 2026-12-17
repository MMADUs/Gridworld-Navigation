import numpy as np


def evaluate_policy_once(env, gamma=0.9, theta=1e-6):
    state_values = np.zeros((env.size, env.size))

    while True:
        new_state_values = state_values.copy()
        delta = 0.0

        for row in range(env.size):
            for col in range(env.size):
                curr_pos = (row, col)

                # ending/terminal state has no future value
                if curr_pos == env.goal_pos:
                    continue

                new_value = 0.0

                # uniform random policy (every action is random)
                for action in env.actions:
                    next_pos, reward, is_done = env.do_transition(curr_pos, action)

                    # bellman expectation equation (uniform constant = 1.0 / 4 action = 0.25)
                    future_value = 0.0 if is_done else gamma * state_values[next_pos]
                    new_value += 0.25 * (reward + future_value)

                # update
                new_state_values[curr_pos] = new_value
                delta = max(delta, abs(new_state_values[curr_pos] - state_values[curr_pos]))

        state_values = new_state_values

        # stop if value changes are negligible, by theta constraint
        if delta < theta:
            break

    return state_values


def evaluate_policy_iter(env, policy, gamma=0.9, theta=1e-6):
    state_values = np.zeros((env.size, env.size))

    while True:
        new_state_values = state_values.copy()
        delta = 0.0

        for row in range(env.size):
            for col in range(env.size):
                curr_pos = (row, col)

                if curr_pos == env.goal_pos:
                    continue

                action = policy[curr_pos]

                next_pos, reward, is_done = env.do_transition(curr_pos, action)
                future_value = 0.0 if is_done else gamma * state_values[next_pos]

                # update
                new_state_values[curr_pos] = reward + future_value
                delta = max(delta, abs(new_state_values[curr_pos] - state_values[curr_pos]))

        state_values = new_state_values

        if delta < theta:
            break

    return state_values
