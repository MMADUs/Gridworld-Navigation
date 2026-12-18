class ChangingMaze:
    def __init__(self, change_step=3000):
        self.size = 6

        self.start_pos = (5, 3)
        self.goal_pos = (0, 5)

        self.actions = {
            0: (-1, 0),
            1: (1, 0),
            2: (0, -1),
            3: (0, 1),
        }

        self.change_step = change_step
        self.total_steps = 0
        self.state = self.start_pos

        self.initial_walls = {(2, col) for col in range(1, 6)}

        self.changed_walls = self.initial_walls - {(2, 5)}

    def reset(self):
        self.state = self.start_pos

        return self.state

    def step(self, action):
        walls = (
            self.initial_walls
            if self.total_steps < self.change_step
            else self.changed_walls
        )

        dr, dc = self.actions[action]

        row, col = self.state

        next_row = max(0, min(self.size - 1, row + dr))
        next_col = max(0, min(self.size - 1, col + dc))

        next_pos = (next_row, next_col)

        if next_pos in walls:
            next_pos = self.state

        self.state = next_pos
        self.total_steps += 1

        terminated = next_pos == self.goal_pos

        reward = 1.0 if terminated else 0.0

        return next_pos, reward, terminated
