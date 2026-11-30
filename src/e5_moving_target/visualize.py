"""Visualization helpers for training logs and trajectory plots."""

import math
import matplotlib.pyplot as plt
import numpy as np
import os

def ensure_dir(path):
    """Create directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def plot_training_curves(history, save_path):
    """Plot training curves for moving‑target experiment.

    Expects history to be a dict-like object with lists under the keys:
    'iter', 'ret', 'goals', 'goal_steps', 'ploss', 'vloss', 'ent', 'rmean', 'rmax'.
    Missing keys are skipped gracefully (no KeyError).
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Training curves – moving target")

    # Return
    ax = axes[0, 0]
    if "iter" in history and "ret" in history:
        ax.plot(history["iter"], history["ret"], marker="o")
        ax.set_title("Average return")
    else:
        ax.set_title("Average return (no data)")
    ax.set_xlabel("Iteration")
    ax.grid(True)

    # Goals per episode
    ax = axes[0, 1]
    if "iter" in history and "goals" in history:
        ax.plot(history["iter"], history["goals"], marker="o")
        ax.set_title("Avg goals per episode")
    elif "iter" in history and "succ" in history:   # fallback for legacy logs
        ax.plot(history["iter"], history["succ"], marker="o")
        ax.set_title("Success rate (legacy)")
    else:
        ax.set_title("Avg goals per episode (no data)")
    ax.set_xlabel("Iteration")
    ax.grid(True)

    # Steps per goal
    ax = axes[0, 2]
    if "iter" in history and "goal_steps" in history:
        ax.plot(history["iter"], history["goal_steps"], marker="o")
        ax.set_title("Avg steps per reached goal")
    else:
        ax.set_title("Avg steps per reached goal (no data)")
    ax.set_xlabel("Iteration")
    ax.grid(True)

    # Losses
    ax = axes[1, 0]
    if "iter" in history and "ploss" in history:
        ax.plot(history["iter"], history["ploss"], label="pi_loss")
    if "iter" in history and "vloss" in history:
        ax.plot(history["iter"], history["vloss"], label="v_loss")
    ax.set_title("Losses")
    ax.legend()
    ax.grid(True)

    # Entropy
    ax = axes[1, 1]
    if "iter" in history and "ent" in history:
        ax.plot(history["iter"], history["ent"], marker="o")
        ax.set_title("Entropy")
    else:
        ax.set_title("Entropy (no data)")
    ax.set_xlabel("Iteration")
    ax.grid(True)

    # PPO ratios
    ax = axes[1, 2]
    if "iter" in history and "rmean" in history:
        ax.plot(history["iter"], history["rmean"], label="ratio mean")
    if "iter" in history and "rmax" in history:
        ax.plot(history["iter"], history["rmax"], label="ratio max")
    ax.set_title("PPO ratios")
    ax.legend()
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)


def plot_evaluation_metrics(eval_summary, save_path=None):
    """Plot evaluation metrics for the moving‑target experiment.

    Handles keys commonly produced by the moving‑target evaluation:
      - reach_rate (greedy_reach, stoch_reach)
      - goals_per_episode (greedy_goals, stoch_goals)
      - steps_per_goal (greedy_steps, stoch_steps)
      - duplicate_rate (greedy_dup, stoch_dup)
    Falls back to legacy keys if present.
    """
    if not eval_summary:
        print("[visualize] Empty evaluation summary – nothing to plot!")
        return

    # Helper to get list from key; convert scalar to list
    def get_list(key):
        if key not in eval_summary:
            return None
        val = eval_summary[key]
        if isinstance(val, (int, float)):
            return [val]
        return list(val)

    seeds = eval_summary.get("seeds", None)
    if seeds is None:
        seeds = ["all"]

    # Detect available metrics
    greedy_reach = get_list("greedy_reach")
    stoch_reach = get_list("stoch_reach")
    greedy_goals = get_list("greedy_goals")
    stoch_goals = get_list("stoch_goals")
    greedy_steps = get_list("greedy_steps")
    stoch_steps = get_list("stoch_steps")
    greedy_dup = get_list("greedy_dup")
    stoch_dup = get_list("stoch_dup")

    # If nothing found, try legacy keys just in case
    if all(v is None for v in [greedy_reach, stoch_reach, greedy_goals, stoch_goals]):
        legacy = {}
        for k in ["greedy_succ", "stoch_succ", "greedy_steps", "stoch_steps"]:
            if k in eval_summary:
                legacy[k] = eval_summary[k]
        if len(legacy) > 0:
            # Fallback to old plotting
            plt.figure(figsize=(10, 5))
            x = np.arange(len(seeds))
            width = 0.35
            if "greedy_succ" in legacy:
                plt.bar(x - width/2, legacy["greedy_succ"], width, label="Greedy")
            if "stoch_succ" in legacy:
                plt.bar(x + width/2, legacy["stoch_succ"], width, label="Stochastic")
            plt.xticks(x, seeds)
            plt.ylim(0, 1.0)
            plt.ylabel("Success rate")
            plt.xlabel("Seed")
            plt.title("Evaluation Success Rate")
            plt.legend()
            plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
        else:
            print("[visualize] No recognized evaluation metrics found in eval_summary.")
            return
    else:
        # Create four subplots: reach, goals, steps, dup
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Evaluation metrics – moving target")

        def plot_group(ax, metric_g, metric_s, title, ylabel):
            if metric_g is not None and metric_s is not None:
                x = np.arange(len(seeds))
                width = 0.35
                ax.bar(x - width/2, metric_g, width, label="Greedy")
                ax.bar(x + width/2, metric_s, width, label="Stochastic")
                ax.set_xticks(x)
                ax.set_xticklabels(seeds)
                ax.legend()
                ax.set_ylabel(ylabel)
                ax.grid(axis="y", alpha=0.3)
            else:
                ax.text(0.5, 0.5, "No data", ha="center", transform=ax.transAxes)
            ax.set_title(title)

        plot_group(axes[0, 0], greedy_reach, stoch_reach, "Reach rate", "Reach")
        plot_group(axes[0, 1], greedy_goals, stoch_goals, "Goals per episode", "Goals/ep")
        plot_group(axes[1, 0], greedy_steps, stoch_steps, "Steps per goal", "Steps/goal")
        plot_group(axes[1, 1], greedy_dup, stoch_dup, "Duplicate rate", "Dup rate")

        plt.tight_layout()

    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150)
        plt.close()
    else:
        plt.show()


def plot_agent_trajectory(env, episode, save_path=None, show=False):
    """
    Plot agent trajectories and optionally target trajectory.
    
    Args:
        env: environment (for dimensions, etc.)
        episode: dict with 'positions' (list per agent) and optionally 'target_positions'
                (list of target positions per step)
        save_path: optional path to save figure
        show: whether to display the figure
    """
    import matplotlib.pyplot as plt

    positions = episode.get("positions", [])
    if not positions:
        print("[visualize] No positions in episode – cannot plot trajectory.")
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    # Plot agent trajectories
    for i, agent_pos in enumerate(positions):
        # agent_pos is list of [x,y] per step
        xs = [p[0] for p in agent_pos]
        ys = [p[1] for p in agent_pos]
        ax.plot(xs, ys, marker='o', markersize=3, label=f"Agent {i+1}")

    target_positions = episode.get("target_positions", [])
    if target_positions:
        # Extract (x, y) points, ignoring None
        points = []
        for pos in target_positions:
            if pos is not None:
                if isinstance(pos[0], (list, tuple)):
                    # Handle multiple targets – take first for simplicity
                    points.append((pos[0][0], pos[0][1]))
                else:
                    points.append((pos[0], pos[1]))

        if points:
            # Split trajectory into segments separated by large jumps (respawns)
            discontinuity_threshold = 1.5   # normal movement is 1.0 per step
            segments = []
            current_segment = []
            for i, (x, y) in enumerate(points):
                if i == 0:
                    current_segment.append((x, y))
                else:
                    prev_x, prev_y = points[i-1]
                    dist = math.hypot(x - prev_x, y - prev_y)
                    if dist > discontinuity_threshold:
                        # Teleport detected → start a new segment
                        if current_segment:
                            segments.append(current_segment)
                        current_segment = [(x, y)]
                    else:
                        current_segment.append((x, y))
            if current_segment:
                segments.append(current_segment)

            # Plot each continuous segment without connecting lines between them
            for seg in segments:
                xs = [p[0] for p in seg]
                ys = [p[1] for p in seg]
                ax.plot(xs, ys, linestyle='--', color='red', marker='x', markersize=5)

            # Fake plot for legend entry
            ax.plot([], [], linestyle='--', color='red', marker='x', markersize=5,
                    label="Target trajectory")

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("Agent and Target Trajectories")
    ax.legend()
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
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
        axes[i].set_title(f"Agent {i}")
        axes[i].set_xlabel("Action")
        axes[i].set_ylabel("Count")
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