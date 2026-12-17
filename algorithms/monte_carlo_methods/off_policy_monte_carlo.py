import numpy as np


def ordinary_importance_sampling(env, target_policy, num_episodes=50_000, gamma=0.9):
    returns_sum = np.zeros((env.size, env.size))
    returns_count = np.zeros((env.size, env.size))

    for episode in range(num_episodes):
        curr_pos = env.reset()
        trajectory = []

        # generate episode using random behavior policy
        while True:
            action = np.random.randint(len(env.actions))

            next_pos, reward, is_done = env.step(action)

            trajectory.append((curr_pos, action, reward))
            curr_pos = next_pos

            if is_done:
                break

        # ignore truncated episodes
        if curr_pos != env.goal_pos:
            continue

        # calculate returns and importance sampling backwards
        G = 0.0
        W = 1.0

        for pos, action, reward in reversed(trajectory):
            G = reward + gamma * G

            target_action = target_policy[pos]

            if action != target_action:
                W = 0.0
            else:
                W *= len(env.actions)

            row, col = pos

            returns_sum[row, col] += W * G
            returns_count[row, col] += 1

        if episode % 1000 == 0:
            print("episode:", episode)

    state_values = np.divide(
        returns_sum,
        returns_count,
        out=np.zeros_like(returns_sum),
        where=returns_count > 0,
    )

    return state_values, returns_count


def weighted_importance_sampling(env, target_policy, num_episodes=50_000, gamma=0.9):
    state_values = np.zeros((env.size, env.size))
    cumulative_weights = np.zeros((env.size, env.size))

    for episode in range(num_episodes):
        curr_pos = env.reset()
        trajectory = []

        # generate episode using random behavior policy
        while True:
            action = np.random.randint(len(env.actions))

            next_pos, reward, done = env.step(action)

            trajectory.append((curr_pos, action, reward))
            curr_pos = next_pos

            if done:
                break

        if curr_pos != env.goal_pos:
            continue

        G = 0.0
        W = 1.0

        # Backward updates
        for state, action, reward in reversed(trajectory):
            G = reward + gamma * G

            if action != target_policy[state]:
                W = 0.0

            if W > 0:
                row, col = state

                cumulative_weights[row, col] += W

                state_values[row, col] += (W / cumulative_weights[row, col]) * (
                    G - state_values[row, col]
                )

            W *= len(env.actions)

        if episode % 1000 == 0:
            print("episode:", episode)

    return state_values, cumulative_weights
