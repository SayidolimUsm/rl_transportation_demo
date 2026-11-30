import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from env_continuous import MultiContinuousEnv, STEP_SIZE
from ppo import Actor, Critic, RunningMeanStd

from utils.trajectory_recorder import record_multi
from utils.results_logger import ResultsSaver, ensure_dir

from visualize import (
    plot_training_curves,
    plot_evaluation_metrics,
    plot_agent_trajectory,
)

torch.set_num_threads(4)

# ---- experiment / run names ----
ENV_NAME = "multi_continuous"
RUN_NAME = "experiment4_v0"

# ---- hyperparameters ----
T = 2048
GAMMA = 0.95
LAM = 0.95
CLIP = 0.2
K_EPOCHS = 4
MINIBATCH = 64
ENT_COEF = 0.001
VF_COEF = 0.5
ACTOR_LR = 1e-3
CRITIC_LR = 1e-3
HIDDEN = 64
ITERATIONS = 100
SEEDS = [0, 1, 2]
N_AGENTS = 2

EVAL_EPISODES = 300
EVAL_SEED = 456
TRAJ_EPISODES = 20

# temporary for testing:
ITERATIONS = 40
SEEDS = [2]


class MultiRolloutBuffer:
    def __init__(self, T, n_agents, obs_dim, gamma=0.95, lam=0.95):
        self.T = T
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.gamma = gamma
        self.lam = lam
        self.reset()

    def reset(self):
        T, n, d = self.T, self.n_agents, self.obs_dim
        self.obs = [torch.zeros(T, d) for _ in range(n)]
        self.actions = [torch.zeros(T, dtype=torch.long) for _ in range(n)]
        self.logprobs = [torch.zeros(T) for _ in range(n)]
        self.rewards = [torch.zeros(T) for _ in range(n)]
        self.dones = [torch.zeros(T) for _ in range(n)]
        self.values = [torch.zeros(T) for _ in range(n)]
        self.adv = [torch.zeros(T) for _ in range(n)]
        self.ret = [torch.zeros(T) for _ in range(n)]
        self.ptr = 0

    def full(self):
        return self.ptr >= self.T

    def add(self, obs_list, actions, logprobs, reward, done, value):
        assert self.ptr < self.T, "buffer full"
        for i in range(self.n_agents):
            self.obs[i][self.ptr] = torch.as_tensor(obs_list[i], dtype=torch.float32)
            self.actions[i][self.ptr] = int(actions[i])
            self.logprobs[i][self.ptr] = float(logprobs[i])
            self.rewards[i][self.ptr] = float(reward)
            self.dones[i][self.ptr] = float(done)
            self.values[i][self.ptr] = float(value)
        self.ptr += 1

    def compute_gae(self, last_value=0.0):
        T = self.ptr

        reward = self.rewards[0][:T]
        value = self.values[0][:T]
        done = self.dones[0][:T]

        adv = torch.zeros(T)
        last_adv = 0.0

        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else value[t + 1].item()
            nonterminal = 1.0 - done[t].item()
            delta = reward[t].item() + self.gamma * next_v * nonterminal - value[t].item()
            last_adv = delta + self.gamma * self.lam * nonterminal * last_adv
            adv[t] = last_adv

        for i in range(self.n_agents):
            self.adv[i][:T] = adv
            self.ret[i][:T] = adv + self.values[i][:T]


def collect_rollout(env, actors, critic, buf, ret_rms):
    ep_returns, ep_lengths, ep_successes = [], [], []

    while buf.ptr + env.max_steps <= buf.T:
        obs_list = env.reset()
        ep_ret, ep_steps, done, success = 0.0, 0, False, False

        while not done:
            obs_tensors = [torch.as_tensor(o, dtype=torch.float32) for o in obs_list]
            concat_obs = torch.cat(obs_tensors)

            with torch.no_grad():
                v_norm = critic(concat_obs).item()
                v_raw = v_norm * ret_rms.std + ret_rms.mean

                actions = []
                logprobs = []
                for i, actor in enumerate(actors):
                    a, lp, _ = actor.act(obs_tensors[i])
                    actions.append(int(a))
                    logprobs.append(float(lp))

            obs_next, rewards_list, done = env.step(actions)
            team_reward = float(sum(rewards_list))

            buf.add(obs_list, actions, logprobs, team_reward, done, v_raw)

            ep_ret += team_reward
            ep_steps += 1

            if any(r > 0 for r in rewards_list):
                success = True

            obs_list = obs_next

        last_tensors = [torch.as_tensor(o, dtype=torch.float32) for o in obs_list]
        with torch.no_grad():
            last_v_norm = critic(torch.cat(last_tensors)).item()
        last_v = last_v_norm * ret_rms.std + ret_rms.mean

        buf.compute_gae(last_value=last_v)

        ep_returns.append(ep_ret)
        ep_lengths.append(ep_steps)
        ep_successes.append(1.0 if success else 0.0)

    return ep_returns, ep_lengths, ep_successes


def update(actors, critic, actor_opts, critic_opt, buf, ret_rms):
    ptr = buf.ptr
    n = buf.n_agents

    obs = [buf.obs[i][:ptr] for i in range(n)]
    actions = [buf.actions[i][:ptr] for i in range(n)]
    old_lp = [buf.logprobs[i][:ptr] for i in range(n)]

    adv = []
    for i in range(n):
        a = buf.adv[i][:ptr]
        a = (a - a.mean()) / (a.std() + 1e-8)
        adv.append(a)

    ret_raw = buf.ret[0][:ptr]
    ret_norm = (ret_raw - ret_rms.mean) / ret_rms.std

    obs_concat = torch.cat(obs, dim=1)  # (ptr, n * obs_dim)

    pi_losses, v_losses, ents = [], [], []
    ratios_mean, ratios_max = [], []

    for _ in range(K_EPOCHS):
        perm = torch.randperm(ptr)

        for start in range(0, ptr, MINIBATCH):
            b = perm[start:start + MINIBATCH]

            # Centralized critic update.
            v_pred = critic(obs_concat[b])
            v_loss = F.mse_loss(v_pred, ret_norm[b])

            critic_opt.zero_grad()
            (VF_COEF * v_loss).backward()
            critic_opt.step()

            # Per-agent policy updates.
            for i in range(n):
                lp, ent = actors[i].evaluate(obs[i][b], actions[i][b])
                ratio = (lp - old_lp[i][b]).exp()

                surr1 = ratio * adv[i][b]
                surr2 = ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * adv[i][b]
                pi_loss = -torch.min(surr1, surr2).mean()
                ent_loss = -ent.mean()

                actor_opts[i].zero_grad()
                (pi_loss + ENT_COEF * ent_loss).backward()
                actor_opts[i].step()

                pi_losses.append(pi_loss.item())
                ents.append(ent.mean().item())
                ratios_mean.append(ratio.mean().item())
                ratios_max.append(ratio.max().item())

            v_losses.append(v_loss.item())

    return dict(
        pi_loss=sum(pi_losses) / len(pi_losses),
        v_loss=sum(v_losses) / len(v_losses),
        ent=sum(ents) / len(ents),
        ratio_mean=sum(ratios_mean) / len(ratios_mean),
        ratio_max=max(ratios_max),
    )


def evaluate(env, actors, n_episodes=EVAL_EPISODES, seed=EVAL_SEED, stochastic=False):
    env.rng = random.Random(seed)

    n_agents = env.n_agents
    reached = 0
    succ_steps = []
    action_counts = [[0, 0, 0, 0] for _ in range(n_agents)]
    same_action_steps = 0
    total_steps = 0

    for _ in range(n_episodes):
        obs_list = env.reset()
        n = 0

        while True:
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

            obs_list, _, done = env.step(actions)
            n += 1
            total_steps += 1

            if len(set(actions)) == 1:
                same_action_steps += 1

            if done:
                break

        any_reached = any(
            math.hypot(env.positions[i][0] - env.goal[0],
                       env.positions[i][1] - env.goal[1]) < STEP_SIZE
            for i in range(n_agents)
        )

        if any_reached:
            reached += 1
            succ_steps.append(n)

    return dict(
        success=reached / n_episodes,
        mean_successful_steps=(sum(succ_steps) / len(succ_steps) if succ_steps else 0.0),
        duplication_ratio=(same_action_steps / total_steps if total_steps else 0.0),
        action_distribution=action_counts,
    )


def train_one(seed, verbose=True):
    random.seed(seed)
    torch.manual_seed(seed)

    env = MultiContinuousEnv(n_agents=N_AGENTS, seed=seed, track_corners=False)

    actors = [
        Actor(obs_dim=env.obs_dim, n_actions=4, hidden=HIDDEN)
        for _ in range(N_AGENTS)
    ]
    critic = Critic(obs_dim=N_AGENTS * env.obs_dim, hidden=HIDDEN)

    actor_opts = [
        torch.optim.Adam(actor.parameters(), lr=ACTOR_LR)
        for actor in actors
    ]
    critic_opt = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR)

    buf = MultiRolloutBuffer(
        T=T,
        n_agents=N_AGENTS,
        obs_dim=env.obs_dim,
        gamma=GAMMA,
        lam=LAM,
    )
    ret_rms = RunningMeanStd()

    save_dir = f"results/{ENV_NAME}/{RUN_NAME}/seed{seed}"
    results = ResultsSaver(save_dir)

    t0 = time.time()

    for it in range(1, ITERATIONS + 1):
        buf.reset()

        ep_ret, ep_len, ep_succ = collect_rollout(env, actors, critic, buf, ret_rms)
        ret_rms.update(buf.ret[0][:buf.ptr])
        stats = update(actors, critic, actor_opts, critic_opt, buf, ret_rms)

        avg_ret = sum(ep_ret) / len(ep_ret)
        avg_succ = sum(ep_succ) / len(ep_succ)
        avg_len = sum(ep_len) / len(ep_len)

        results.add_metrics({
            "iter": it,
            "ret": avg_ret,
            "succ": avg_succ,
            "len": avg_len,
            "ploss": stats["pi_loss"],
            "vloss": stats["v_loss"],
            "ent": stats["ent"],
            "rmean": stats["ratio_mean"],
            "rmax": stats["ratio_max"],
        })

        if verbose:
            print(
                f" it {it:3d} | eps {len(ep_ret):3d} | "
                f"ret {avg_ret:7.2f} | succ {avg_succ:5.1%} | "
                f"len {avg_len:5.1f} | "
                f"pi {stats['pi_loss']:7.3f} v {stats['v_loss']:6.3f} "
                f"ent {stats['ent']:5.3f} rmean {stats['ratio_mean']:.3f} "
                f"rmax {stats['ratio_max']:.2f}"
            )

        if it % 10 == 0 or it == ITERATIONS:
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


def main():
    print("=" * 82)
    print("EXPERIMENT 4 (v0): multi-agent MAPPO-lite, centralized critic")
    print(
        f" T={T} gamma={GAMMA} lam={LAM} clip={CLIP} K={K_EPOCHS} "
        f"mb={MINIBATCH} n_agents={N_AGENTS}"
    )
    print(
        f" ent_coef={ENT_COEF} actor_lr={ACTOR_LR} critic_lr={CRITIC_LR}"
    )
    print("=" * 82)
    print(
        f"{'seed':<5}{'greedy':>10}{'stoch':>10}"
        f"{'dup_g':>10}{'dup_s':>10}{'g_steps':>10}{'s_steps':>10}{'train_s':>10}"
    )
    print("-" * 80)

    eval_results = {}

    for seed in SEEDS:
        print(f"\n--- seed {seed} ---")
        env, actors, critic, elapsed, results = train_one(seed, verbose=True)

        g = evaluate(env, actors, stochastic=False)
        s = evaluate(env, actors, stochastic=True)

        save_dir = f"results/{ENV_NAME}/{RUN_NAME}/seed{seed}"

        eval_summary = {
            "seeds": [seed],
            "greedy_succ": [g["success"]],
            "greedy_steps": [g["mean_successful_steps"]],
            "greedy_dup": [g["duplication_ratio"]],
            "stoch_succ": [s["success"]],
            "stoch_steps": [s["mean_successful_steps"]],
            "stoch_dup": [s["duplication_ratio"]],
        }

        results.save_eval_summary(eval_summary)
        plot_evaluation_metrics(
            eval_summary,
            save_path=os.path.join(save_dir, "eval_metrics.png"),
        )

        trajectories = record_multi(
            env,
            actors,
            n_episodes=TRAJ_EPISODES,
            seed=EVAL_SEED,
        )
        results.save_trajectories(trajectories)

        for idx, ep in enumerate(trajectories[:5]):
            plot_agent_trajectory(
                env,
                ep,
                save_path=os.path.join(save_dir, f"traj_{idx}.png"),
            )

        results.save_models(actors, [critic])

        eval_results[seed] = {
            "greedy": g,
            "stoch": s,
        }

        print(
            f"seed {seed}: greedy={g['success']:.1%} "
            f"(steps {g['mean_successful_steps']:.1f}, "
            f"dup {g['duplication_ratio']:.1%}) "
            f"stoch={s['success']:.1%} "
            f"(steps {s['mean_successful_steps']:.1f}, "
            f"dup {s['duplication_ratio']:.1%}) "
            f"time={elapsed:.1f}s"
        )
        print(f" greedy actions: {g['action_distribution']}")
        print(f" stoch actions: {s['action_distribution']}")

    mean_greedy = sum(r["greedy"]["success"] for r in eval_results.values()) / len(SEEDS)
    mean_stoch = sum(r["stoch"]["success"] for r in eval_results.values()) / len(SEEDS)
    mean_dup_g = sum(r["greedy"]["duplication_ratio"] for r in eval_results.values()) / len(SEEDS)
    mean_dup_s = sum(r["stoch"]["duplication_ratio"] for r in eval_results.values()) / len(SEEDS)

    print("\n" + "=" * 82)
    print(
        f"mean greedy: {mean_greedy:.1%} "
        f"mean stoch: {mean_stoch:.1%} | "
        f"mean dup greedy: {mean_dup_g:.1%} "
        f"mean dup stoch: {mean_dup_s:.1%}"
    )
    print("=" * 82)


if __name__ == "__main__":
    main()