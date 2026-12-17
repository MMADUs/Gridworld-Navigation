import numpy as np


def mc_control(env, num_episodes=50_000, gamma=0.9, epsilon=0.1):
    n_actions = len(env.actions)

    # state action value table
    Q = np.zeros((env.size, env.size, n_actions))

    # track cumulative returns & visit counts
    returns_sum = np.zeros_like(Q)
    returns_count = np.zeros_like(Q)

    for episode in range(num_episodes):
        curr_pos = env.reset()
        trajectory = []

        # generate episode using epsilon-greedy action selection
        while True:
            row, col = curr_pos

            if np.random.random() < epsilon:
                action = np.random.randint(n_actions)
            else:
                action = np.random.choice(
                    np.flatnonzero(Q[row, col] == Q[row, col].max())
                )

            next_pos, reward, is_done = env.step(action)

            trajectory.append((curr_pos, action, reward))
            curr_pos = next_pos

            if is_done:
                break

        # skip time-limit truncated episodes
        if curr_pos != env.goal_pos:
            continue

        episode_returns = []
        G = 0.0

        for pos, action, reward in reversed(trajectory):
            G = reward + gamma * G
            episode_returns.append(G)

        episode_returns.reverse()

        # first-visit MC updates for state-action pairs
        visited_pairs = set()

        for (pos, action, reward), G in zip(trajectory, episode_returns):
            pair = (pos, action)

            if pair in visited_pairs:
                continue

            visited_pairs.add(pair)

            row, col = pos

            returns_sum[row, col, action] += G
            returns_count[row, col, action] += 1

            Q[row, col, action] = (
                returns_sum[row, col, action] / returns_count[row, col, action]
            )

        if episode % 1000 == 0:
            print("episode:", episode)

    # extract greedy policy from learned Q-values
    policy = np.zeros((env.size, env.size), dtype=int)

    for row in range(env.size):
        for col in range(env.size):
            if (row, col) == env.goal_pos:
                continue

            policy[row, col] = np.argmax(Q[row, col])

    return Q, policy, returns_count


def exploring_starts_mc_control(env, num_episodes=50_000, gamma=0.9):
    n_actions = len(env.actions)

    # state action value table
    Q = np.zeros((env.size, env.size, n_actions))

    # track cumulative returns & visit counts
    returns_sum = np.zeros_like(Q)
    returns_count = np.zeros_like(Q)

    # all non-terminal states
    nonterm_states = [
        (row, col)
        for row in range(env.size)
        for col in range(env.size)
        if (row, col) != env.goal_pos
    ]

    # init policy: random action per state
    policy = np.random.randint(n_actions, size=(env.size, env.size))

    for episode in range(num_episodes):
        # exploring start
        start_pos = nonterm_states[np.random.randint(len(nonterm_states))]
        curr_pos = env.reset(start_pos=start_pos)

        # random initial action
        action = np.random.randint(n_actions)

        trajectory = []

        # generate episode using epsilon-greedy action selection
        while True:
            next_pos, reward, is_done = env.step(action)

            trajectory.append((curr_pos, action, reward))
            curr_pos = next_pos

            if is_done:
                break

            # follow current greedy policy
            row, col = curr_pos
            action = policy[row, col]

        # skip time-limit truncated episodes
        if curr_pos != env.goal_pos:
            continue

        episode_returns = []
        G = 0.0

        for pos, action, reward in reversed(trajectory):
            G = reward + gamma * G
            episode_returns.append(G)

        episode_returns.reverse()

        # first-visit MC updates for state-action pairs
        visited_pairs = set()

        for (pos, action, reward), G in zip(trajectory, episode_returns):
            pair = (pos, action)

            if pair in visited_pairs:
                continue

            visited_pairs.add(pair)

            row, col = pos

            returns_sum[row, col, action] += G
            returns_count[row, col, action] += 1

            Q[row, col, action] = (
                returns_sum[row, col, action] / returns_count[row, col, action]
            )

        # policy improvement
        for row, col in nonterm_states:
            best_actions = np.flatnonzero(Q[row, col] == Q[row, col].max())
            policy[row, col] = np.random.choice(best_actions)

        if episode % 1000 == 0:
            print("episode:", episode)

    return Q, policy, returns_count
