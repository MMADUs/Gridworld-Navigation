import numpy as np


def visit_mc_prediction(env, first_visit, num_episodes=10_000, gamma=0.9):
    returns_sum = np.zeros((env.size, env.size))
    returns_count = np.zeros((env.size, env.size))

    for episode in range(num_episodes):
        curr_pos = env.reset()
        trajectory = []

        # generate 1 episode using random policy
        while True:
            action = np.random.choice(list(env.actions))
            next_pos, reward, is_done = env.step(action)

            trajectory.append((curr_pos, reward))
            curr_pos = next_pos

            if is_done:
                break

        # ignore time-limit truncations
        # only want episodes that actually reached the goal
        if curr_pos != env.goal_pos:
            continue

        # calculate returns backwards
        episode_returns = []
        G = 0.0

        for pos, reward in reversed(trajectory):
            G = reward + gamma * G
            episode_returns.append(G)

        episode_returns.reverse()

        # first-visit update
        visited_pos = set()

        for (pos, reward), G in zip(trajectory, episode_returns):
            if pos in visited_pos and first_visit:
                continue

            visited_pos.add(pos)

            row, col = pos
            returns_sum[row, col] += G
            returns_count[row, col] += 1

        if episode % 1000 == 0:
            print("episode:", episode)

    # calculate avg return for each state
    state_values = np.divide(
        returns_sum,
        returns_count,
        out=np.zeros_like(returns_sum),
        where=returns_count > 0,
    )

    return state_values, returns_count