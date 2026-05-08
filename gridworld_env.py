import numpy as np


class GridWorldEnv:
    """Simple 5x5 GridWorld for static-mode Naive DQN homework.

    Grid coordinates: (row, col) with (0,0) top-left.
    Actions: 0=up,1=down,2=left,3=right
    """

    def __init__(self, mode="static"):
        self.size = 5
        self.player_start = (2, 1)
        self.goal = (4, 4)
        self.pit = (2, 2)
        self.walls = {(1, 3), (3, 1), (4, 3)}
        self.max_steps = 200
        if mode not in {"static", "player"}:
            raise ValueError("mode must be 'static' or 'player'")
        self.mode = mode

        # Valid starts exclude terminal/blocked cells.
        self.valid_starts = [
            (r, c)
            for r in range(self.size)
            for c in range(self.size)
            if (r, c) not in self.walls and (r, c) != self.goal and (r, c) != self.pit
        ]
        self.reset()

    def reset(self):
        if self.mode == "player":
            idx = np.random.randint(0, len(self.valid_starts))
            self.player = self.valid_starts[idx]
        else:
            self.player = tuple(self.player_start)
        self.steps = 0
        return self._get_state()

    def _get_state(self):
        # one-hot position of player on 5x5 grid -> 25-dim vector
        s = np.zeros(self.size * self.size, dtype=np.float32)
        idx = self.player[0] * self.size + self.player[1]
        s[idx] = 1.0
        return s

    def step(self, action):
        self.steps += 1
        r, c = self.player
        if action == 0:
            nr, nc = r - 1, c
        elif action == 1:
            nr, nc = r + 1, c
        elif action == 2:
            nr, nc = r, c - 1
        elif action == 3:
            nr, nc = r, c + 1
        else:
            raise ValueError("invalid action")

        # check bounds
        if not (0 <= nr < self.size and 0 <= nc < self.size):
            nr, nc = r, c

        # check walls
        if (nr, nc) in self.walls:
            nr, nc = r, c

        self.player = (nr, nc)

        done = False
        reward = -1.0  # step penalty

        if self.player == self.goal:
            reward = 10.0
            done = True
        elif self.player == self.pit:
            reward = -10.0
            done = True

        if self.steps >= self.max_steps:
            done = True

        return self._get_state(), reward, done, {}

    def render(self):
        grid = [['.' for _ in range(self.size)] for _ in range(self.size)]
        for (wr, wc) in self.walls:
            grid[wr][wc] = '#'
        pr, pc = self.player
        grid[pr][pc] = 'P'
        gr, gc = self.goal
        grid[gr][gc] = 'G'
        prt = '\n'.join(' '.join(row) for row in grid)
        print(prt)
