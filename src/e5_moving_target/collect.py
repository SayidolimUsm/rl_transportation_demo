import torch


def collect_rollout_moving(env, actors, critic, buf, ret_rms):
    """
    Collect rollout episodes until buffer is full.

    Returns dict:
        returns: list of team rewards per episode
        lengths: list of episode lengths
        goals_reached: list of goals reached per episode
        goal_steps: list of steps needed per reached goal
    """
    ep_returns = []
    ep_lengths = []
    ep_goals_reached = []
    ep_goal_steps = []

    while buf.ptr + env.max_steps <= buf.T:
        obs_list = env.reset()

        ep_ret = 0.0
        ep_steps = 0
        goals_reached = 0
        steps_for_current_goal = 0
        done = False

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

            obs_next, rewards, done = env.step(actions)
            team_reward = float(rewards[0])

            buf.add(obs_list, actions, logprobs, team_reward, done, v_raw)

            ep_ret += team_reward
            ep_steps += 1
            steps_for_current_goal += 1

            if team_reward > 0:
                goals_reached += 1
                ep_goal_steps.append(steps_for_current_goal)
                steps_for_current_goal = 0

            obs_list = obs_next

        # Terminal value (only used for bootstrap when done == False)
        last_tensors = [torch.as_tensor(o, dtype=torch.float32) for o in obs_list]
        with torch.no_grad():
            last_v_norm = critic(torch.cat(last_tensors)).item()
        last_v = last_v_norm * ret_rms.std + ret_rms.mean

        buf.compute_gae(last_value=last_v)

        ep_returns.append(ep_ret)
        ep_lengths.append(ep_steps)
        ep_goals_reached.append(goals_reached)

    return {
        "returns": ep_returns,
        "lengths": ep_lengths,
        "goals_reached": ep_goals_reached,
        "goal_steps": ep_goal_steps,
    }