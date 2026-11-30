"""Utilities for saving training results, metrics, and trajectories."""

from collections import defaultdict
import json
import os
import csv
import numpy as np
import torch


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


class NumpyJSONEncoder(json.JSONEncoder):
    """Custom JSON encoder that converts numpy types to native Python."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        # Let the base class raise TypeError for unsupported types
        return super().default(obj)


def save_json(obj, path):
    ensure_dir(os.path.dirname(path))
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)


def save_csv(data_dict, path):
    """data_dict: dict of lists with same length."""
    ensure_dir(os.path.dirname(path))
    keys = list(data_dict.keys())
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        rows = zip(*[data_dict[k] for k in keys])
        writer.writerows(rows)


def save_model(model, path):
    ensure_dir(os.path.dirname(path))
    torch.save(model.state_dict(), path)


def load_model(model, path):
    model.load_state_dict(torch.load(path))
    return model


class ResultsSaver:
    def __init__(self, save_dir):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.history = defaultdict(list)   # dynamic keys

    def add_metrics(self, metrics_dict):
        for key, value in metrics_dict.items():
            self.history[key].append(value)

    def save_history(self):
        file_path = os.path.join(self.save_dir, "history.json")
        with open(file_path, "w") as f:
            json.dump(dict(self.history), f, indent=2)

    def save_eval_summary(self, eval_dict):
        file_path = os.path.join(self.save_dir, "eval_summary.json")
        with open(file_path, "w") as f:
            json.dump(eval_dict, f, indent=2)

    def save_trajectories(self, trajectories):
        file_path = os.path.join(self.save_dir, "trajectories.json")
        with open(file_path, 'w') as f:
            json.dump(trajectories, f, indent=2, cls=NumpyJSONEncoder)

    def save_models(self, actors, critic):
        """
        Save actor and critic models.

        `actors` : list of actor models (or a single model).
        `critic` : single critic model or a list/tuple of critic models.
        """
        # Normalise actors to list
        if not isinstance(actors, (list, tuple)):
            actors = [actors]

        # Normalise critic to list (or single)
        if isinstance(critic, (list, tuple)):
            critic_state = [c.state_dict() for c in critic]
        else:
            critic_state = critic.state_dict()

        torch.save(
            {
                "actors": [actor.state_dict() for actor in actors],
                "critic": critic_state,
            },
            os.path.join(self.save_dir, "models.pt")
        )