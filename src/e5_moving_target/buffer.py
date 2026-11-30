import torch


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

        # Shared reward/value ⇒ identical GAE for all agents
        reward = self.rewards[0][:T]
        value = self.values[0][:T]
        done = self.dones[0][:T]

        adv = torch.zeros(T)
        last_adv = 0.0

        for t in reversed(range(T)):
            next_v = last_value if t == T - 1 else value[t + 1].item()
            nonterminal = 1.0 - done[t].item()
            delta =reward[t].item() + self.gamma * next_v * nonterminal - value[t].item()
            last_adv = delta + self.gamma * self.lam * nonterminal * last_adv
            adv[t] = last_adv

        for i in range(self.n_agents):
            self.adv[i][:T] = adv
            self.ret[i][:T] = adv + self.values[i][:T]