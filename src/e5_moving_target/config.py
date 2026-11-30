from dataclasses import dataclass, asdict


@dataclass
class Config:
    # experiment
    env_name: str = "multi_continuous_moving"
    run_name: str = "experiment5_v0"

    # environment
    n_agents: int = 2
    grid_size: int = 7
    max_steps: int = 128
    max_goals: int = 4
    goal_timeout: int = None          # None = only move after reach
    sensor_range: float = 1.0

    # PPO
    T: int = 2048
    gamma: float = 0.95
    lamb: float = 0.95
    clip: float = 0.2
    k_epochs: int = 4
    minibatch: int = 64
    ent_coef: float = 0.001
    vf_coef: float = 0.5
    actor_lr: float = 1e-3
    critic_lr: float = 1e-3
    hidden: int = 64

    # training
    iterations: int = 100
    seeds: tuple = (0, 1, 2)

    # evaluation
    eval_episodes: int = 300
    eval_seed: int = 999
    traj_episodes: int = 20

    def to_dict(self):
        return asdict(self)