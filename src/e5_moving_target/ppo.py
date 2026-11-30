"""PPO components for the single-agent prototype (v2).

Two separate networks, no shared trunk. The v1 shared trunk caused the value
gradient (v_loss ~20) to dominate the policy features (pi_loss ~0.005),
starving the policy. Separate networks + separate optimizers remove that
interference.

Return normalization is handled in train_ppo_single.py with a running
mean/std. The buffer stores RAW (denormalized) values; the training loop
normalizes the value target against the running stats.
"""
import torch
import torch.nn as nn
from torch.distributions import Categorical


# --------------------------------------------------------------------- networks
class Actor(nn.Module):
    """Policy network only — no value head."""
    def __init__(self, obs_dim, n_actions=4, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)  # logits

    def act(self, x):
        """x: (d,). Returns (a, logprob, entropy)."""
        logits = self.forward(x)
        dist = Categorical(logits=logits)
        a = dist.sample()
        return a, dist.log_prob(a), dist.entropy()

    def evaluate(self, x, a):
        """x: (B, d), a: (B,). Returns (logprob, entropy)."""
        logits = self.forward(x)
        dist = Categorical(logits=logits)
        return dist.log_prob(a), dist.entropy()


class Critic(nn.Module):
    """Value network only — outputs normalized values (see train loop)."""
    def __init__(self, obs_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------- running stats
class RunningMeanStd:
    """Welford running mean/variance for scalar return normalization.

    Starts at (mean=0, std=1) so early training uses raw returns; shifts to
    the actual return distribution after the first rollout batch.
    """
    def __init__(self, eps=1e-4):
        self.mean  = 0.0
        self.var   = 1.0
        self.count = eps

    def update(self, x):
        x = x.detach().reshape(-1)
        n = x.numel()
        if n == 0:
            return
        batch_mean = x.mean().item()
        batch_var  = x.var(unbiased=False).item() if n > 1 else 0.0
        delta = batch_mean - self.mean
        total = self.count + n
        self.mean = self.mean + delta * n / total
        m2 = (self.var * self.count
              + batch_var * n
              + delta ** 2 * self.count * n / total)
        self.var   = m2 / total
        self.count = total

    @property
    def std(self):
        return max(self.var, 1e-8) ** 0.5


# ------------------------------------------------------------------ buffer
class RolloutBuffer:
    """On-policy buffer for a single agent. Stores raw values (denormalized)."""
    def __init__(self, T, obs_dim, gamma=0.95, lam=0.95):
        self.T       = T
        self.obs_dim = obs_dim
        self.gamma   = gamma
        self.lam     = lam
        self.reset()

    def reset(self):
        T, d = self.T, self.obs_dim
        self.obs      = torch.zeros(T, d)
        self.actions  = torch.zeros(T, dtype=torch.long)
        self.logprobs = torch.zeros(T)
        self.rewards  = torch.zeros(T)
        self.dones    = torch.zeros(T)
        self.values   = torch.zeros(T)
        self.adv      = torch.zeros(T)
        self.ret      = torch.zeros(T)
        self.ptr      = 0

    def add(self, obs, action, logprob, reward, done, value):
        """value is the RAW (denormalized) critic output."""
        assert self.ptr < self.T, "buffer full"
        self.obs[self.ptr]      = torch.as_tensor(obs, dtype=torch.float32)
        self.actions[self.ptr]  = int(action)
        self.logprobs[self.ptr] = float(logprob)
        self.rewards[self.ptr]  = float(reward)
        self.dones[self.ptr]    = float(done)
        self.values[self.ptr]   = float(value)
        self.ptr += 1

    def full(self):
        return self.ptr >= self.T

    def compute_gae(self, last_value=0.0):
        """Standard GAE on RAW values and RAW rewards.

        last_value is V(s_T) in raw units (denormalized by the caller).
        """
        T = self.ptr
        adv = torch.zeros(T)
        last_adv = 0.0
        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else self.values[t + 1].item()
            nonterminal = 1.0 - self.dones[t].item()
            delta = (self.rewards[t].item()
                     + self.gamma * next_v * nonterminal
                     - self.values[t].item())
            last_adv = delta + self.gamma * self.lam * nonterminal * last_adv
            adv[t] = last_adv
        self.adv[:T] = adv
        self.ret[:T] = adv + self.values[:T]