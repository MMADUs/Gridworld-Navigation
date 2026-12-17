from environment.gridworld import GridWorld
from environment.gridworld_agent import RandomAgent


def grid_world_experiment():
    env = GridWorld(size=5)

    state = env.reset()
    print("initial state", state)

    actions = [3, 3, 1, 1, 1, 3, 3, 1]

    for act in actions:
        next_state, reward, done = env.step(action=act)

        print(
            f"action: {act} | "
            f"state: {next_state} | "
            f"reward: {reward} | "
            f"done: {done}"
        )

        if done:
            break


def random_agent():
    env = GridWorld(size=5)
    agent = RandomAgent(n_actions=4)

    state = env.reset()
    total_reward = 0

    env.render()

    while True:
        action = agent.random_action()
        next_state, reward, done = env.step(action)

        total_reward += reward
        state = next_state

        print(
            f"action: {action} | "
            f"state: {state} | "
            f"reward: {reward}"
        )

        env.render()

        if done:
            break

    print("\nepisode finished!")
    print("steps:", env.steps)
    print("total reward:", total_reward)


if __name__ == "__main__":
    # grid_world_experiment()
    random_agent()
