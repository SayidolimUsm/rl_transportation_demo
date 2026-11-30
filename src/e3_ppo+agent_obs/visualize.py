"""Visualization helpers for training logs and trajectory plots."""

import matplotlib.pyplot as plt
import numpy as np
import os

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def plot_training_curves(history, save_path=None):
    """
    history: dict with keys like 'iter', 'ret', 'succ', 'len', 'ploss',
             'vloss', 'ent', 'rmean'.
    """
    if not history:
        return

    plt.figure(figsize=(12, 10))

    # Success & return
    plt.subplot(2, 2, 1)
    plt.plot(history['iter'], history['succ'], label='success rate', marker='o')
    plt.plot(history['iter'], history['ret'], label='return', marker='x')
    plt.xlabel('Iteration')
    plt.ylabel('Value')
    plt.title('Success & Return')
    plt.legend()
    plt.grid(alpha=0.3)

    # Episode length
    plt.subplot(2, 2, 2)
    plt.plot(history['iter'], history['len'], label='ep_len', marker='o', color='orange')
    plt.xlabel('Iteration')
    plt.ylabel('Steps')
    plt.title('Episode Length')
    plt.grid(alpha=0.3)

    # Losses
    plt.subplot(2, 2, 3)
    plt.plot(history['iter'], history['ploss'], label='policy loss', marker='o')
    plt.plot(history['iter'], history['vloss'], label='value loss', marker='x')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Losses')
    plt.legend()
    plt.grid(alpha=0.3)

    # Entropy & reward mean
    plt.subplot(2, 2, 4)
    plt.plot(history['iter'], history['ent'], label='entropy', marker='o')
    plt.plot(history['iter'], history['rmean'], label='rmean', marker='x')
    plt.xlabel('Iteration')
    plt.ylabel('Value')
    plt.title('Entropy & RewardMean')
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_evaluation_metrics(eval_stats, save_path=None):
    """
    eval_stats: dict with keys 'seed', 'greedy_succ', 'greedy_steps',
                'greedy_dup', 'stoch_succ', 'stoch_steps', 'stoch_dup'.
    Shows bar chart of success rates.
    """
    seeds = [str(s) for s in eval_stats['seeds']]
    x = np.arange(len(seeds))
    width = 0.35

    plt.figure(figsize=(10, 5))
    plt.bar(x - width/2, eval_stats['greedy_succ'], width, label='Greedy')
    plt.bar(x + width/2, eval_stats['stoch_succ'], width, label='Stochastic')
    plt.xticks(x, seeds)
    plt.ylim(0, 1.0)
    plt.ylabel('Success rate')
    plt.xlabel('Seed')
    plt.title('Evaluation Success Rate')
    plt.legend()
    plt.grid(axis='y', alpha=0.3)

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()

def plot_agent_trajectory(env, episode, save_path=None, show=False):
    """
    episode: dict with:
        - 'goal': [x, y]
        - 'positions': list per agent, each a list of [x,y] over time
        - 'actions': optional
        - 'success': bool
    """
    n_agents = len(episode['positions'])
    plt.figure(figsize=(8, 8))

    # Draw grid bounds slightly larger
    grid = getattr(env, 'grid', 7.0)
    plt.xlim(-0.5, grid + 0.5)
    plt.ylim(-0.5, grid + 0.5)
    plt.grid(alpha=0.3)

    colors = plt.cm.tab10(np.linspace(0, 1, n_agents))
    for i in range(n_agents):
        pos = episode['positions'][i]
        xs = [p[0] for p in pos]
        ys = [p[1] for p in pos]
        plt.plot(xs, ys, marker='o', markersize=3,
                 color=colors[i], label=f'Agent {i}', linewidth=1.5)
        # Start and end markers
        plt.scatter(xs[0], ys[0], marker='o', s=100,
                    edgecolors=colors[i], facecolors='none')
        plt.scatter(xs[-1], ys[-1], marker='X', s=100,
                    color=colors[i])

    # Goal
    plt.scatter(episode['goal'][0], episode['goal'][1],
                marker='*', s=250, c='red', label='Goal', zorder=5)

    plt.title(f"Trajectory {'Success' if episode.get('success') else 'Failure'}")
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.legend()
    plt.gca().set_aspect('equal', adjustable='box')

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150)
        plt.close()
    if show:
        plt.show()

def plot_action_distribution(actions, action_names=None, save_path=None):
    """Bar plot of action frequencies for each agent."""
    if not actions:
        return
    n_agents = len(actions)
    fig, axes = plt.subplots(1, n_agents, figsize=(4 * n_agents, 4))
    if n_agents == 1:
        axes = [axes]
    for i, acts in enumerate(actions):
        counts = np.bincount(acts, minlength=4)
        axes[i].bar(range(4), counts)
        axes[i].set_title(f'Agent {i}')
        axes[i].set_xlabel('Action')
        axes[i].set_ylabel('Count')
        if action_names:
            axes[i].set_xticks(range(4))
            axes[i].set_xticklabels(action_names)
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()