"""Evaluation-only trajectory logger for single- and multi-agent envs.

Records positions, actions, rewards, searched flags, goal, success, and steps.
Greedy by default; set stochastic=True to record sampled-policy paths.
"""

import json
import math
import random

import torch
from torch.distributions import Categorical

from env_continuous import STEP_SIZE


def _pick_action(logits, stochastic):
    if stochastic:
        return int(Categorical(logits=logits).sample().item())
    return int(logits.argmax().item())


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def record_single(env, actor, n_episodes=5, seed=999, stochastic=False):
    """Record trajectories from a single-agent trained policy."""
    env.rng = random.Random(seed)

    episodes = []
    track = env.track_corners

    for ep_idx in range(n_episodes):
        obs = env.reset()
        ep = {
            "episode": ep_idx,
            "goal": list(env.goal),
            "positions": [list(env.pos)],
            "actions": [],
            "rewards": [],
            "searched_flags": [list(env.searched)] if track else None,
        }

        done = False
        while not done:
            with torch.no_grad():
                logits = actor(torch.as_tensor(obs, dtype=torch.float32))
            a = _pick_action(logits, stochastic)

            ep["actions"].append(a)
            obs, r, done = env.step(a)

            ep["rewards"].append(float(r))
            ep["positions"].append(list(env.pos))
            if track:
                ep["searched_flags"].append(list(env.searched))

        dist_to_goal = math.hypot(
            env.goal[0] - env.pos[0],
            env.goal[1] - env.pos[1],
        )
        ep["success"] = dist_to_goal < STEP_SIZE
        ep["steps"] = len(ep["actions"])
        episodes.append(ep)

    return episodes


def record_multi(env, actors, n_episodes=5, seed=999, stochastic=False):
    """Record trajectories from a multi-agent trained policy."""
    env.rng = random.Random(seed)

    n_agents = env.n_agents
    track = env.track_corners
    episodes = []

    for ep_idx in range(n_episodes):
        obs_list = env.reset()
        ep = {
            "episode": ep_idx,
            "goal": list(env.goal),
            "positions": [[list(p)] for p in env.positions],
            "actions": [[] for _ in range(n_agents)],
            "rewards": [],
            "searched_flags": (
                [[list(flags)] for flags in env.searched] if track else None
            ),
        }

        done = False
        while not done:
            actions = []
            with torch.no_grad():
                for i, actor in enumerate(actors):
                    logits = actor(
                        torch.as_tensor(obs_list[i], dtype=torch.float32)
                    )
                    a = _pick_action(logits, stochastic)
                    actions.append(a)
                    ep["actions"][i].append(a)

            obs_list, rewards, done = env.step(actions)
            ep["rewards"].append([float(r) for r in rewards])

            for i in range(n_agents):
                ep["positions"][i].append(list(env.positions[i]))
                if track:
                    ep["searched_flags"][i].append(list(env.searched[i]))

        any_reached = any(
            math.hypot(
                env.goal[0] - env.positions[i][0],
                env.goal[1] - env.positions[i][1],
            ) < STEP_SIZE
            for i in range(n_agents)
        )

        ep["success"] = any_reached
        ep["steps"] = len(ep["rewards"])
        episodes.append(ep)

    return episodes