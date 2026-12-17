import numpy as np 


class GridWorld:
    def __init__(self, size=5, max_steps=100):
        self.size = size
        self.max_steps = max_steps

        self.start_pos = (0, 0)
        self.goal_pos = (size - 1, size - 1)

        self.actions = {
            0: (-1, 0), # up
            1: (1, 0),  # down
            2: (0, -1), # left
            3: (0, 1),  # right
        }

        self.reset()

    def reset(self, start_pos=None):
        self.curr_pos = self.start_pos if start_pos is None else start_pos
        self.steps = 0

        return self.curr_pos 

    def move_by_action(self, curr_pos, action):
        row, col = curr_pos 
        row_change, col_change = self.actions[action]

        new_row = np.clip(row + row_change, 0, self.size - 1)
        new_col = np.clip(col + col_change, 0, self.size - 1)

        return int(new_row), int(new_col)

    def get_reward(self, next_state):
        return 10 if next_state == self.goal_pos else -1

    def do_transition(self, state, action):
        if state == self.goal_pos:
            return state, 0, True

        next_pos = self.move_by_action(state, action)
        reward = self.get_reward(next_pos)

        is_done = next_pos == self.goal_pos

        return next_pos, reward, is_done

    def step(self, action):
        next_pos, reward, is_done = self.do_transition(self.curr_pos, action)

        self.curr_pos = next_pos
        self.steps += 1

        reached_limit = self.steps >= self.max_steps and not is_done
        is_finish = is_done or reached_limit

        return self.curr_pos, reward, is_finish

    def render(self):
        grid = np.full((self.size, self.size), ".", dtype=str)

        grid[self.goal_pos] = "G"
        grid[self.curr_pos] = "A"

        for row in grid:
            print(" ".join(row))

        print()