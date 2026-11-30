import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from config import Config
from env import MultiContinuousEnv
from ppo import Actor, Critic, RunningMeanStd

from train_seed import train_one
from evaluate import evaluate_moving
from trajectory_recorder import record_multi_moving
from results_logger import ResultsSaver

from visualize import plot_evaluation_metrics, plot_agent_trajectory


def add_positions_to_episodes(trajectories):
    """
    Convert trajectory episodes to include a 'positions' key.

    Each episode is expected to have either:
      - 'states' or 'observations': list of per-step arrays of shape
        (n_agents, obs_dim) or (obs_dim,)
    The first two columns of each agent's observation are assumed to be its
    (x, y) position.
    """
    for ep in trajectories:
        if "positions" in ep and ep["positions"]:
            continue   # already correct

        # Try to find the observation source
        states = ep.get("states") or ep.get("observations") or ep.get("obs")
        if states is None:
            ep["positions"] = []
            continue

        # Convert states to list of numpy arrays
        step_positions = []
        for obs in states:
            arr = np.array(obs, dtype=float)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            # Assume first two columns per agent are (x, y)
            pos = arr[:, :2].tolist()   # list of [x, y] for each agent
            step_positions.append(pos)

        # Transpose: list of lists per agent
        if step_positions:
            n_agents = len(step_positions[0])
            per_agent = [[] for _ in range(n_agents)]
            for step in step_positions:
                for i, pos in enumerate(step):
                    per_agent[i].append(pos)
            ep["positions"] = per_agent
        else:
            ep["positions"] = []


def main():
    config = Config(
        iterations=40,          # quick test
        seeds=(2,),
        n_agents=2,
    )

    print("=" * 82)
    print("EXPERIMENT 5 (v0): moving target, MAPPO-lite")
    print(f" env={config.env_name} run={config.run_name}")
    print(f" max_goals={config.max_goals} goal_timeout={config.goal_timeout}")
    print(f" T={config.T} gamma={config.gamma} lam={config.lamb} clip={config.clip}")
    print(f" K={config.k_epochs} mb={config.minibatch} n_agents={config.n_agents}")
    print("=" * 82)

    eval_results = {}

    for seed in config.seeds:
        print(f"\n--- seed {seed} ---")
        env, actors, critic, elapsed, results = train_one(seed, config, verbose=True)

        g = evaluate_moving(env, actors, n_episodes=config.eval_episodes, seed=config.eval_seed, stochastic=False)
        s = evaluate_moving(env, actors, n_episodes=config.eval_episodes, seed=config.eval_seed, stochastic=True)

        save_dir = f"results/{config.env_name}/{config.run_name}/seed{seed}"

        # Use keys that plot_evaluation_metrics expects
        eval_summary = {
            "seeds": [seed],
            "greedy_reach": g["goal_reach_rate"],
            "greedy_goals": g["mean_goals_per_episode"],
            "greedy_steps": g["mean_steps_per_goal"],
            "greedy_dup": g["duplication_ratio"],
            "stoch_reach": s["goal_reach_rate"],
            "stoch_goals": s["mean_goals_per_episode"],
            "stoch_steps": s["mean_steps_per_goal"],
            "stoch_dup": s["duplication_ratio"],
        }

        results.save_eval_summary(eval_summary)
        plot_evaluation_metrics(eval_summary, save_path=os.path.join(save_dir, "eval_metrics.png"))

        trajectories = record_multi_moving(
            env,
            actors,
            n_episodes=config.traj_episodes,
            seed=config.eval_seed,
            stochastic=False,
        )
        # Add positions to each trajectory episode
        add_positions_to_episodes(trajectories)
        results.save_trajectories(trajectories)

        for idx, ep in enumerate(trajectories[:5]):
            plot_agent_trajectory(
                env,
                ep,
                save_path=os.path.join(save_dir, f"traj_{idx}.png"),
            )

        results.save_models(actors, [critic])

        eval_results[seed] = {"greedy": g, "stoch": s}

        print(
            f"seed {seed}: greedy reach={g['goal_reach_rate']:.1%} "
            f"goals/ep={g['mean_goals_per_episode']:.2f} "
            f"steps/goal={g['mean_steps_per_goal']:.1f} "
            f"dup={g['duplication_ratio']:.1%}"
        )
        print(
            f"          stoch reach={s['goal_reach_rate']:.1%} "
            f"goals/ep={s['mean_goals_per_episode']:.2f} "
            f"steps/goal={s['mean_steps_per_goal']:.1f} "
            f"dup={s['duplication_ratio']:.1%}"
        )
        print(f" greedy actions: {g['action_distribution']}")
        print(f" stoch actions: {s['action_distribution']}")

    # Aggregate across seeds
    avg_g_reach = sum(r["greedy"]["goal_reach_rate"] for r in eval_results.values()) / len(config.seeds)
    avg_s_reach = sum(r["stoch"]["goal_reach_rate"] for r in eval_results.values()) / len(config.seeds)
    avg_g_dup = sum(r["greedy"]["duplication_ratio"] for r in eval_results.values()) / len(config.seeds)
    avg_s_dup = sum(r["stoch"]["duplication_ratio"] for r in eval_results.values()) / len(config.seeds)

    print("\n" + "=" * 82)
    print(
        f"mean greedy reach: {avg_g_reach:.1%} | "
        f"mean stoch reach: {avg_s_reach:.1%}"
    )
    print(
        f"mean greedy dup: {avg_g_dup:.1%} | "
        f"mean stoch dup: {avg_s_dup:.1%}"
    )
    print("=" * 82)


if __name__ == "__main__":
    main()