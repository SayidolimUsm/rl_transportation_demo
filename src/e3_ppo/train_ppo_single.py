"""Experiment 3 (v2) — single-agent PPO with separate actor/critic networks,
return normalization, and diagnostics.

Changes vs v1:
  * Actor and Critic are separate modules with separate optimizers.
  * Critic predicts normalized returns; raw values are recovered at rollout
    time by denormalizing with a running mean/std.
  * Logs ratio_mean, ratio_max, and both greedy + stochastic eval.
  * ENT_COEF lowered from 0.01 to 0.001.

Run: python train_ppo_single.py
"""
import random
import time

import torch
import torch.nn.functional as F
from torch.distributions import Categorical

from env_continuous import ContinuousDeliveryEnv, STEP_SIZE
from ppo import Actor, Critic, RolloutBuffer, RunningMeanStd

from trajectory_recorder import record_single, save_json

torch.set_num_threads(4)

# ---- hyperparameters ----
T          = 2048
GAMMA      = 0.95
LAM        = 0.95
CLIP       = 0.2
K_EPOCHS   = 4
MINIBATCH  = 64
ENT_COEF   = 0.001
VF_COEF    = 0.5          # now only scales critic loss magnitude (separate opt)
ACTOR_LR   = 1e-3
CRITIC_LR  = 1e-3
HIDDEN     = 64
ITERATIONS = 100
SEEDS      = [0, 1, 2]

EVAL_EPISODES = 300
EVAL_SEED     = 999

# temporary for testing:
ITERATIONS = 60
SEEDS      = [0]

# ------------------------------------------------------------------ rollout
def collect_rollout(env, actor, critic, buf, ret_rms):
    """Fill buf with whole episodes. Store denormalized values in buf."""
    ep_returns, ep_lengths, ep_successes = [], [], []
    while buf.ptr + env.max_steps <= buf.T:
        s = env.reset()
        ep_ret, ep_steps, done, success = 0.0, 0, False, False
        while not done:
            with torch.no_grad():
                s_t = torch.as_tensor(s, dtype=torch.float32)
                a, lp, _ = actor.act(s_t)
                v_norm   = critic(s_t).item()
                v_raw    = v_norm * ret_rms.std + ret_rms.mean
            s2, r, done = env.step(int(a))
            buf.add(s, a, lp, r, done, v_raw)
            ep_ret += r
            ep_steps += 1
            if r > 0:
                success = True
            s = s2
        ep_returns.append(ep_ret)
        ep_lengths.append(ep_steps)
        ep_successes.append(1.0 if success else 0.0)

    with torch.no_grad():
        v_norm = critic(torch.as_tensor(s, dtype=torch.float32)).item()
        last_v = v_norm * ret_rms.std + ret_rms.mean
    buf.compute_gae(last_value=last_v)
    return ep_returns, ep_lengths, ep_successes


# ------------------------------------------------------------------ update
def update(actor, critic, actor_opt, critic_opt, buf, ret_rms):
    ptr     = buf.ptr
    obs     = buf.obs[:ptr]
    acts    = buf.actions[:ptr]
    old_lp  = buf.logprobs[:ptr]
    adv     = buf.adv[:ptr]
    ret_raw = buf.ret[:ptr]

    # Advantage normalization (raw units → zero mean, unit variance)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    # Critic target in normalized space
    ret_norm = (ret_raw - ret_rms.mean) / ret_rms.std

    pi_losses, v_losses, ents = [], [], []
    ratios_mean, ratios_max = [], []

    for _ in range(K_EPOCHS):
        perm = torch.randperm(ptr)
        for start in range(0, ptr, MINIBATCH):
            b = perm[start:start + MINIBATCH]

            # --- policy update ---
            lp, ent = actor.evaluate(obs[b], acts[b])
            ratio   = (lp - old_lp[b]).exp()
            surr1   = ratio * adv[b]
            surr2   = ratio.clamp(1.0 - CLIP, 1.0 + CLIP) * adv[b]
            pi_loss = -torch.min(surr1, surr2).mean()
            ent_loss = -ent.mean()

            actor_opt.zero_grad()
            (pi_loss + ENT_COEF * ent_loss).backward()
            actor_opt.step()

            # --- critic update ---
            v_pred = critic(obs[b])
            v_loss = F.mse_loss(v_pred, ret_norm[b])

            critic_opt.zero_grad()
            (VF_COEF * v_loss).backward()
            critic_opt.step()

            # --- stats ---
            pi_losses.append(pi_loss.item())
            v_losses.append(v_loss.item())
            ents.append(ent.mean().item())
            ratios_mean.append(ratio.mean().item())
            ratios_max.append(ratio.max().item())

    return dict(
        pi_loss     = sum(pi_losses) / len(pi_losses),
        v_loss      = sum(v_losses) / len(v_losses),
        ent         = sum(ents) / len(ents),
        ratio_mean  = sum(ratios_mean) / len(ratios_mean),
        ratio_max   = max(ratios_max),
    )


# ------------------------------------------------------------------ eval
def evaluate(env, actor, n_episodes=EVAL_EPISODES, seed=EVAL_SEED, stochastic=False):
    """Greedy (argmax) or stochastic (sample) evaluation with action counts."""
    env.rng = random.Random(seed)
    reached, succ_steps = 0, []
    action_counts = [0, 0, 0, 0]
    for _ in range(n_episodes):
        s = env.reset()
        n = 0
        while True:
            with torch.no_grad():
                logits = actor(torch.as_tensor(s, dtype=torch.float32))
            if stochastic:
                a = int(Categorical(logits=logits).sample().item())
            else:
                a = int(logits.argmax().item())
            action_counts[a] += 1
            s, _, done = env.step(a)
            n += 1
            if done:
                break
        d = ((env.pos[0] - env.goal[0]) ** 2
             + (env.pos[1] - env.goal[1]) ** 2) ** 0.5
        if d < STEP_SIZE:
            reached += 1
            succ_steps.append(n)
    return dict(
        success            = reached / n_episodes,
        mean_successful_steps = (sum(succ_steps) / len(succ_steps) if succ_steps else 0.0),
        action_distribution = action_counts,
    )


# ------------------------------------------------------------------ training
def train_one(seed, verbose=True):
    random.seed(seed)
    torch.manual_seed(seed)
    env        = ContinuousDeliveryEnv(seed=seed, track_corners=True)
    actor      = Actor(obs_dim=env.obs_dim, n_actions=4, hidden=HIDDEN)
    critic     = Critic(obs_dim=env.obs_dim, hidden=HIDDEN)
    actor_opt  = torch.optim.Adam(actor.parameters(),  lr=ACTOR_LR)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR)
    buf        = RolloutBuffer(T=T, obs_dim=env.obs_dim, gamma=GAMMA, lam=LAM)
    ret_rms    = RunningMeanStd()

    t0 = time.time()
    for it in range(1, ITERATIONS + 1):
        buf.reset()
        ep_ret, ep_len, ep_succ = collect_rollout(env, actor, critic, buf, ret_rms)
        # Update running stats from THIS rollout's raw returns, then update.
        ret_rms.update(buf.ret[:buf.ptr])
        stats = update(actor, critic, actor_opt, critic_opt, buf, ret_rms)
        if verbose:
            print(f"  it {it:3d} | eps {len(ep_ret):3d} | "
                  f"ret {sum(ep_ret)/len(ep_ret):7.2f} | "
                  f"succ {sum(ep_succ)/len(ep_succ):5.1%} | "
                  f"len {sum(ep_len)/len(ep_len):5.1f} | "
                  f"pi {stats['pi_loss']:7.3f} v {stats['v_loss']:6.3f} "
                  f"ent {stats['ent']:5.3f} rmean {stats['ratio_mean']:.3f} "
                  f"rmax {stats['ratio_max']:.2f}")
    return env, actor, critic, time.time() - t0


def main():
    print("=" * 82)
    print("EXPERIMENT 3 (v2): single-agent PPO, separate actor/critic, ret norm")
    print(f"  T={T}  gamma={GAMMA}  lam={LAM}  clip={CLIP}  K={K_EPOCHS}  "
          f"mb={MINIBATCH}")
    print(f"  ent_coef={ENT_COEF}  actor_lr={ACTOR_LR}  critic_lr={CRITIC_LR}")
    print("=" * 82)
    print(f"{'seed':<5}{'greedy':>10}{'stoch':>10}"
          f"{'g_steps':>10}{'s_steps':>10}{'train_s':>10}")
    print("-" * 55)

    results = {}
    for seed in SEEDS:
        print(f"\n--- seed {seed} ---")
        env, actor, critic, elapsed = train_one(seed, verbose=True)
        g = evaluate(env, actor, stochastic=False)
        s = evaluate(env, actor, stochastic=True)
        g_traj = record_single(env, actor, n_episodes=5, seed=EVAL_SEED)
        save_json(g_traj, f"trajectories_single_seed{seed}.json")
        results[seed] = {"greedy": g, "stoch": s}
        print(f"seed {seed}: greedy={g['success']:.1%} "
              f"(steps {g['mean_successful_steps']:.1f})  "
              f"stoch={s['success']:.1%} (steps {s['mean_successful_steps']:.1f})  "
              f"time={elapsed:.1f}s")
        print(f"  greedy actions: {g['action_distribution']}   "
              f"stoch actions: {s['action_distribution']}")

    mean_greedy = sum(r["greedy"]["success"] for r in results.values()) / len(SEEDS)
    mean_stoch  = sum(r["stoch"]["success"]  for r in results.values()) / len(SEEDS)
    print("\n" + "=" * 82)
    print(f"mean greedy: {mean_greedy:.1%}    mean stoch: {mean_stoch:.1%}")
    print("=" * 82)


if __name__ == "__main__":
    main()