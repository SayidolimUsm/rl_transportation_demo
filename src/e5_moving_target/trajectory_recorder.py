"""Trajectory recorder for moving-target multi-agent environment.

Stores per-episode data as JSON‑serializable Python objects.
"""

import numpy as np
import torch


def _to_serializable(obj):
    """Recursively convert numpy scalars/arrays to native Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_serializable(v) for v in obj)
    return obj


def record_multi_moving(env, actors, n_episodes=5, seed=0, stochastic=False, max_steps=None):
    """
    Record several trajectories from the environment.

    Parameters
    ----------
    env : MultiContinuousEnv
        The environment instance.
    actors : list of Actor models
        Policy networks used to select actions.
    n_episodes : int
        Number of episodes to record.
    seed : int
        Random seed for reproducibility.
    stochastic : bool
        If True, sample actions from the policy; otherwise use greedy actions.
    max_steps : int or None
        Optional maximum steps per episode (defaults to env internal limit).

    Returns
    -------
    episodes : list of dict
        Each dict contains JSON‑serializable data:
          - 'goal': list (or nested list) representing goal position(s)
          - 'observations': list of lists, each step contains observation list
          - 'actions': list of lists of ints
          - 'rewards': list of floats
          - 'success': bool
    """
    episodes = []

    for ep_idx in range(n_episodes):
        # Seed for reproducibility (env.reset does not accept seed)
        np.random.seed(seed + ep_idx)
        if hasattr(env, "seed"):
            try:
                env.seed(seed + ep_idx)
            except Exception:
                pass

        # Reset environment – no seed argument!
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]          # some envs return (obs, info)

        done = False
        step = 0

        # Extract goal (if attribute exists) and convert to serializable
        goal_raw = getattr(env, "current_goal", None)
        goal_serializable = _to_serializable(goal_raw) if goal_raw is not None else None

        episode = {
            "goal": goal_serializable,
            "observations": [],
            "actions": [],
            "rewards": [],
            "success": False,
        }

        # Initialize empty list for target positions
        episode["target_positions"] = []

        while not done:
            # Store raw observation as Python list (serializable)
            episode["observations"].append(_to_serializable(obs))

            # Retrieve current target (goal) position from the environment
            target_now = getattr(env, "goal", None)
            if target_now is None and isinstance(info, dict):
                target_now = info.get("goal", None)
            episode["target_positions"].append(_to_serializable(target_now) if target_now is not None else None)
            
            # ---------- Action selection ----------
            # Convert obs to tensor(s) and get actions from actors.
            # Assume obs is shape (n_agents, obs_dim) or (n_agents, obs_dim, ...)
            # and actor.forward returns action probabilities (or logits).
            actions = []
            for i, actor in enumerate(actors):
                # Extract per‑agent observation
                if isinstance(obs, np.ndarray):
                    if obs.ndim == 1:
                        agent_obs = obs                      # single agent case
                    else:
                        agent_obs = obs[i]                   # multi-agent, take row i
                elif isinstance(obs, list):
                    agent_obs = obs[i]
                else:
                    agent_obs = obs

                # Convert to torch tensor (float)
                tensor_obs = torch.tensor(agent_obs, dtype=torch.float32).unsqueeze(0)

                # Get action probabilities from actor
                # (Adjust this line to match your Actor forward signature)
                action_probs = actor(tensor_obs)             # shape (1, n_actions)

                if stochastic:
                    dist = torch.distributions.Categorical(action_probs)
                    action = dist.sample().item()
                else:
                    action = torch.argmax(action_probs, dim=-1).item()

                actions.append(int(action))   # ensure native int

            # Step environment – handles both 3-tuple and 4-tuple returns
            raw_result = env.step(actions)
            if isinstance(raw_result, tuple):
                if len(raw_result) == 4:
                    next_obs, reward, done, info = raw_result
                elif len(raw_result) >= 3:
                    next_obs, reward, done = raw_result[:3]
                    info = raw_result[3] if len(raw_result) > 3 else {}
                else:
                    # Fallback: assume first element is obs, second is reward, done=False
                    next_obs = raw_result[0]
                    reward = raw_result[1] if len(raw_result) > 1 else 0.0
                    done = False
                    info = {}
            else:
                # If env.step returns a single obs (unlikely), treat reward=0, done=False
                next_obs = raw_result
                reward = 0.0
                done = False
                info = {}

            # Convert reward to float (could be numpy scalar)
            reward_serializable = _to_serializable(reward)
            episode["actions"].append(actions)
            episode["rewards"].append(reward_serializable)
            
            obs = next_obs
            step += 1

            if max_steps is not None and step >= max_steps:
                break

        # Determine success from info if possible; otherwise infer from done/reward
        if isinstance(info, dict) and "success" in info:
            episode["success"] = bool(info["success"])
        else:
            # Fallback: assume success if done and final reward > 0 (adjust as needed)
            episode["success"] = bool(done)

        episodes.append(episode)

    return episodes