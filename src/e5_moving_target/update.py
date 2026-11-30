import torch
import torch.nn.functional as F


def update_policy(actors, critic, actor_opts, critic_opt, buf, ret_rms, config):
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

    for _ in range(config.k_epochs):
        perm = torch.randperm(ptr)

        for start in range(0, ptr, config.minibatch):
            b = perm[start:start + config.minibatch]

            # Centralized critic update
            v_pred = critic(obs_concat[b])
            v_loss = F.mse_loss(v_pred, ret_norm[b])

            critic_opt.zero_grad()
            (config.vf_coef * v_loss).backward()
            critic_opt.step()

            # Per-agent policy updates
            for i in range(n):
                lp, ent = actors[i].evaluate(obs[i][b], actions[i][b])
                ratio = (lp - old_lp[i][b]).exp()

                surr1 = ratio * adv[i][b]
                surr2 = ratio.clamp(1.0 - config.clip, 1.0 + config.clip) * adv[i][b]
                pi_loss = -torch.min(surr1, surr2).mean()
                ent_loss = -ent.mean()

                actor_opts[i].zero_grad()
                (pi_loss + config.ent_coef * ent_loss).backward()
                actor_opts[i].step()

                pi_losses.append(pi_loss.item())
                ents.append(ent.mean().item())
                ratios_mean.append(ratio.mean().item())
                ratios_max.append(ratio.max().item())

            v_losses.append(v_loss.item())

    return {
        "pi_loss": sum(pi_losses) / len(pi_losses),
        "v_loss": sum(v_losses) / len(v_losses),
        "ent": sum(ents) / len(ents),
        "ratio_mean": sum(ratios_mean) / len(ratios_mean),
        "ratio_max": max(ratios_max),
    }