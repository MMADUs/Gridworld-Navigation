import numpy as np


def improve_policy_once(env, values, gamma=0.9):
    policy = np.zeros((env.size, env.size), dtype=int)

    for row in range(env.size):
        for col in range(env.size):
            curr_pos = (row, col)

            # skip ending state
            if curr_pos == env.goal_pos:
                continue

            action_values = []

            for action in env.actions:
                next_pos, reward, is_done = env.do_transition(curr_pos, action)

                future_value = 0.0 if is_done else gamma * values[next_pos]
                action_value = reward + future_value
                action_values.append(action_value)

            policy[curr_pos] = np.argmax(action_values)

    return policy


def improve_policy_iter(env, policy, values, gamma=0.9):
    is_policy_stable = True

    for row in range(env.size):
        for col in range(env.size):
            curr_pos = (row, col)

            if curr_pos == env.goal_pos:
                continue

            old_action = policy[curr_pos]

            action_values = []

            for action in env.actions:
                next_pos, reward, done = env.do_transition(curr_pos, action)

                future_value = 0.0 if done else gamma * values[next_pos]
                action_value = reward + future_value
                action_values.append(action_value)

            best_action = np.argmax(action_values)

            policy[curr_pos] = best_action

            if old_action != best_action:
                is_policy_stable = False

    return policy, is_policy_stable
