import math
import random

STEP_SIZE = 1.0  # movement step and reach threshold


class MultiContinuousEnv:
    """
    Continuous grid environment for multiple agents searching for a moving goal.

    Agents move on a discrete grid of size (grid_size x grid_size).
    Actions: 0 = up, 1 = right, 2 = down, 3 = left.
    Partial observation includes own position and goal vector if within
    sensor range (equal to STEP_SIZE), otherwise zeros.
    """

    def __init__(
        self,
        n_agents=2,
        seed=0,
        track_corners=False,
        grid_size=7,
        max_steps=128,
        max_goals=4,
        goal_timeout=None,   # if not None, goal relocates after this many steps
        sensor_range=STEP_SIZE,
    ):
        self.n_agents = n_agents
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.max_goals = max_goals
        self.goal_timeout = goal_timeout
        self.sensor_range = sensor_range
        self.track_corners = track_corners

        self.rng = random.Random(seed)

        # observation dimension: 2 (own pos) + 2 (goal if seen) + optional corner flags
        self.obs_dim = 2 + 2
        if self.track_corners:
            self.obs_dim += 4

        self.positions = None
        self.goal = None
        self.goal_counter = 0
        self.steps = 0
        self.steps_since_goal_move = 0

    def reset(self):
        """Reset environment and return initial observations."""
        corner_width = 1.0   # size of corner zone in grid cells

        # Agents spawn in bottom corners:
        # even-index agents -> bottom-left, odd-index -> bottom-right
        self.positions = []
        for i in range(self.n_agents):
            if i % 2 == 0:  # bottom-left
                x = self.rng.uniform(0, corner_width)
                y = self.rng.uniform(0, corner_width)
            else:           # bottom-right
                x = self.rng.uniform(self.grid_size - 1 - corner_width, self.grid_size - 1)
                y = self.rng.uniform(0, corner_width)
            self.positions.append([x, y])

        # Target starts at the top edge (y = grid_size - 1)
        self.goal = [
            self.rng.uniform(0, self.grid_size - 1),
            self.grid_size - 1,
        ]

        self.goal_counter = 0
        self.steps = 0
        self.steps_since_goal_move = 0

        return self._get_obs()

    def step(self, actions):
        """Execute one step given actions for each agent.
        Returns (obs_next, rewards_list, done).
        """
        self.steps += 1
        self.steps_since_goal_move += 1

        # ---- 1. Agents move ----
        for i, a in enumerate(actions):
            x, y = self.positions[i]
            if a == 0:        # up
                y = min(y + STEP_SIZE, self.grid_size - 1)
            elif a == 1:      # right
                x = min(x + STEP_SIZE, self.grid_size - 1)
            elif a == 2:      # down
                y = max(y - STEP_SIZE, 0)
            elif a == 3:      # left
                x = max(x - STEP_SIZE, 0)
            else:
                raise ValueError(f"Invalid action {a}")
            self.positions[i] = [x, y]

        # ---- 2. Check capture BEFORE the target moves ----
        reached = any(
            math.hypot(
                self.positions[i][0] - self.goal[0],
                self.positions[i][1] - self.goal[1],
            )
            < STEP_SIZE
            for i in range(self.n_agents)
        )

        reward = 0.0
        if reached:
            reward = 1.0
            self.goal_counter += 1
            # New target appears at the top
            self.goal = self._random_top_position(exclude=self.goal)
            self.steps_since_goal_move = 0
        elif self.goal_timeout is not None and self.steps_since_goal_move >= self.goal_timeout:
            # Target relocates to top after timeout
            self.goal = self._random_top_position(exclude=self.goal)
            self.steps_since_goal_move = 0
        else:
            # ---- 3. Target moves downward ----
            self.goal[1] -= STEP_SIZE   # move down by one cell

            # If target moves past the bottom, respawn at top
            if self.goal[1] < 0:
                self.goal = self._random_top_position(exclude=self.goal)
                self.steps_since_goal_move = 0

        # ---- 4. Done condition unchanged ----
        done = (self.steps >= self.max_steps) or (self.goal_counter >= self.max_goals)

        # Team reward shared by all agents
        rewards = [reward] * self.n_agents

        return self._get_obs(), rewards, done

    def _get_obs(self):
        """Return observation for each agent."""
        obs_list = []
        for i in range(self.n_agents):
            obs = [self.positions[i][0], self.positions[i][1]]

            # Goal visible only within sensor range
            dist = math.hypot(
                self.positions[i][0] - self.goal[0],
                self.positions[i][1] - self.goal[1],
            )
            if dist < self.sensor_range:
                obs.extend([self.goal[0], self.goal[1]])
            else:
                obs.extend([0.0, 0.0])

            if self.track_corners:
                # Add one-hot flags for each corner (0..3: BL, BR, TL, TR)
                x, y = self.positions[i]
                eps = 0.1
                flags = [
                    1.0 if (x < eps and y < eps) else 0.0,                     # bottom-left
                    1.0 if (x > self.grid_size - 1 - eps and y < eps) else 0.0, # bottom-right
                    1.0 if (x < eps and y > self.grid_size - 1 - eps) else 0.0, # top-left
                    1.0 if (x > self.grid_size - 1 - eps and y > self.grid_size - 1 - eps) else 0.0, # top-right
                ]
                obs.extend(flags)

            obs_list.append(obs)
        return obs_list

    def _random_position(self, exclude=None):
        """Generate a random position, optionally excluding a given point."""
        pos = None
        while True:
            pos = [
                self.rng.uniform(0, self.grid_size - 1),
                self.rng.uniform(0, self.grid_size - 1),
            ]
            if exclude is None or math.hypot(pos[0] - exclude[0], pos[1] - exclude[1]) > 1.0:
                break
        return pos

    def _random_top_position(self, exclude=None):
        """Generate a random position on the top edge (y = grid_size - 1)."""
        pos = None
        while True:
            pos = [
                self.rng.uniform(0, self.grid_size - 1),
                self.grid_size - 1,
            ]
            if exclude is None or math.hypot(pos[0] - exclude[0], pos[1] - exclude[1]) > 1.0:
                break
        return pos