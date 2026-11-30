"""Utilities for saving training results, metrics, and trajectories."""

import json
import os
import csv
import torch

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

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
    """
    Helps collect metrics during training and saves them later.
    """
    def __init__(self, save_dir):
        self.save_dir = save_dir
        ensure_dir(save_dir)
        self.history = {
            'iter': [],
            'ret': [],
            'succ': [],
            'len': [],
            'ploss': [],
            'vloss': [],
            'ent': [],
            'rmean': [],
            'rmax': [],
        }

    def add_metrics(self, metrics):
        """
        metrics: dict containing keys matching self.history.
        """
        for k in self.history:
            if k in metrics:
                self.history[k].append(metrics[k])

    def save_history(self, filename='history.csv'):
        save_csv(self.history, os.path.join(self.save_dir, filename))
        save_json(self.history, os.path.join(self.save_dir, 'history.json'))

    def save_eval_summary(self, eval_summary, filename='eval_summary.json'):
        save_json(eval_summary, os.path.join(self.save_dir, filename))

    def save_trajectories(self, episodes, filename='trajectories.json'):
        save_json(episodes, os.path.join(self.save_dir, filename))

    def save_models(self, actors, critics, prefix='final'):
        for i, actor in enumerate(actors):
            save_model(actor, os.path.join(self.save_dir, f'{prefix}_actor_{i}.pt'))
        for i, critic in enumerate(critics):
            save_model(critic, os.path.join(self.save_dir, f'{prefix}_critic_{i}.pt'))