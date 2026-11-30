import math
import random

import torch
from torch.distributions import Categorical

from env import STEP_SIZE


def evaluate_moving(env, actors, n_episodes=300, seed=999, stochastic=False):
    env.rng = random.Random(seed)

    n_agents = env.n_agents
    goals_reached_total = 0
    goals_presented_total = 0
    goal_steps = []

    action_counts = [[0, 0, 0, 0] for _ in range(n_agents)]
    same_action_steps = 0
    total_steps = 0

    for _ in range(n_episodes):
        obs_list = env.reset()

        episode_goals_reached = 0
        steps_for_current_goal = 0
        done = False

        while not done:
            actions = []

            for i, actor in enumerate(actors):
                with torch.no_grad():
                    logits = actor(torch.as_tensor(obs_list[i], dtype=torch.float32))

                    if stochastic:
                        a = int(Categorical(logits=logits).sample().item())
                    else:
                        a = int(logits.argmax().item())

                    actions.append(a)
                    action_counts[i][a] += 1

            obs_list, rewards, done = env.step(actions)

            total_steps += 1
            steps_for_current_goal += 1

            if len(set(actions)) == 1:
                same_action_steps += 1

            if rewards[0] > 0:
                episode_goals_reached += 1
                goal_steps.append(steps_for_current_goal)
                steps_for_current_goal = 0

        # Goals presented this episode
        if episode_goals_reached == env.max_goals:
            goals_presented_total += env.max_goals
        else:
            goals_presented_total += episode_goals_reached + 1

        goals_reached_total += episode_goals_reached

    return {
        "goal_reach_rate": goals_reached_total / goals_presented_total,
        "mean_goals_per_episode": goals_reached_total / n_episodes,
        "mean_steps_per_goal": (sum(goal_steps) / len(goal_steps) if goal_steps else 0.0),
        "duplication_ratio": (same_action_steps / total_steps if total_steps else 0.0),
        "action_distribution": action_counts,
    }