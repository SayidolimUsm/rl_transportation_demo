import os
import random
import time

import torch
import torch.nn.functional as F

from env import MultiContinuousEnv
from ppo import Actor, Critic, RunningMeanStd

from buffer import MultiRolloutBuffer
from collect import collect_rollout_moving
from update import update_policy
from results_logger import ResultsSaver

from visualize import plot_training_curves


def train_one(seed, config, verbose=True):
    random.seed(seed)
    torch.manual_seed(seed)

    env = MultiContinuousEnv(
        n_agents=config.n_agents,
        seed=seed,
        track_corners=False,
        grid_size=config.grid_size,
        max_steps=config.max_steps,
        max_goals=config.max_goals,
        goal_timeout=config.goal_timeout,
        sensor_range=config.sensor_range,
    )

    actors = [
        Actor(obs_dim=env.obs_dim, n_actions=4, hidden=config.hidden)
        for _ in range(config.n_agents)
    ]
    critic = Critic(obs_dim=config.n_agents * env.obs_dim, hidden=config.hidden)

    actor_opts = [
        torch.optim.Adam(actor.parameters(), lr=config.actor_lr)
        for actor in actors
    ]
    critic_opt = torch.optim.Adam(critic.parameters(), lr=config.critic_lr)

    buf = MultiRolloutBuffer(
        T=config.T,
        n_agents=config.n_agents,
        obs_dim=env.obs_dim,
        gamma=config.gamma,
        lam=config.lamb,
    )
    ret_rms = RunningMeanStd()

    save_dir = f"results/{config.env_name}/{config.run_name}/seed{seed}"
    results = ResultsSaver(save_dir)

    t0 = time.time()

    for it in range(1, config.iterations + 1):
        buf.reset()

        rollout = collect_rollout_moving(env, actors, critic, buf, ret_rms)
        ret_rms.update(buf.ret[0][:buf.ptr])
        stats = update_policy(actors, critic, actor_opts, critic_opt, buf, ret_rms, config)

        avg_ret = sum(rollout["returns"]) / len(rollout["returns"])
        avg_len = sum(rollout["lengths"]) / len(rollout["lengths"])
        avg_goals = sum(rollout["goals_reached"]) / len(rollout["goals_reached"])
        avg_goal_steps = (
            sum(rollout["goal_steps"]) / len(rollout["goal_steps"])
            if rollout["goal_steps"] else 0.0
        )

        results.add_metrics({
            "iter": it,
            "ret": avg_ret,
            "len": avg_len,
            "goals": avg_goals,
            "goal_steps": avg_goal_steps,
            "ploss": stats["pi_loss"],
            "vloss": stats["v_loss"],
            "ent": stats["ent"],
            "rmean": stats["ratio_mean"],
            "rmax": stats["ratio_max"],
        })

        if verbose:
            print(
                f" it {it:3d} | eps {len(rollout['returns']):3d} | "
                f"ret {avg_ret:6.2f} | goals {avg_goals:4.1f} | "
                f"steps/goal {avg_goal_steps:5.1f} | "
                f"pi {stats['pi_loss']:6.3f} v {stats['v_loss']:6.3f} "
                f"ent {stats['ent']:5.3f} rmean {stats['ratio_mean']:.3f} "
                f"rmax {stats['ratio_max']:.2f}"
            )

        if it % 10 == 0 or it == config.iterations:
            results.save_history()
            plot_training_curves(
                results.history,
                save_path=os.path.join(save_dir, "training_curves.png"),
            )

    results.save_history()
    plot_training_curves(
        results.history,
        save_path=os.path.join(save_dir, "training_curves.png"),
    )

    return env, actors, critic, time.time() - t0, results