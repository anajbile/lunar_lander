"""
Utility functions for the SAR Drone DQN project.

Provides seeding, device selection, logging setup, and config loading.
"""

import os
import random
import yaml
import numpy as np
import torch


def load_config(config_path="configs/dqn_config.yaml"):
    """Load hyperparameters from YAML config file.

    Centralizes all hyperparameters in one place, avoiding magic numbers
    scattered across scripts. Every value traces back to the approved plan.
    """
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed):
    """Set random seeds for reproducibility across all libraries.

    Reproducibility is critical for comparing treatment vs. baseline:
    identical seeds ensure the only difference is the reward shaping target
    (Lecture 4: controlled experiments require isolating one variable).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def select_device(device_flag="auto"):
    """Select compute device for PyTorch.

    Args:
        device_flag: 'cpu', 'mps', or 'auto'.
            'auto' selects MPS if available on Apple Silicon, else CPU.

    Returns:
        str: Device string compatible with SB3/PyTorch.

    The DQN network is small (2x64 FC layers, 10-dim input), so CPU may
    outperform MPS due to kernel launch overhead. benchmark_device.py
    measures this empirically.
    """
    if device_flag == "auto":
        if torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    elif device_flag == "mps":
        if not torch.backends.mps.is_available():
            print("WARNING: MPS requested but not available. Falling back to CPU.")
            return "cpu"
        return "mps"
    elif device_flag == "cpu":
        return "cpu"
    else:
        raise ValueError(f"Unknown device: {device_flag}. Use 'cpu', 'mps', or 'auto'.")


def get_log_dir(base_dir="results/logs", experiment_name="treatment", seed=0):
    """Create and return a TensorBoard log directory.

    TensorBoard logging captures training curves (reward, episode length,
    exploration epsilon, loss, Q-value estimates) for diagnosing the five
    failure modes identified in the project plan.
    """
    log_dir = os.path.join(base_dir, f"{experiment_name}_seed{seed}")
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def get_model_dir(base_dir="results/models", experiment_name="treatment", seed=0):
    """Create and return a model checkpoint directory."""
    model_dir = os.path.join(base_dir, f"{experiment_name}_seed{seed}")
    os.makedirs(os.path.dirname(model_dir) if os.path.dirname(model_dir) else model_dir, exist_ok=True)
    return model_dir


def generate_eval_targets(seed=42, n_targets=20, x_range=(-1.0, 1.0)):
    """Generate a fixed set of held-out survivor target positions for evaluation.

    Uses a dedicated seed so the evaluation set is identical across all
    training runs (treatment and baseline). This is essential for a fair
    comparison: both agents are evaluated on the exact same 20 survivor
    positions they never saw during training.

    Args:
        seed: RNG seed for reproducibility.
        n_targets: Number of target positions to generate.
        x_range: (min_x, max_x) range for survivor x-positions.

    Returns:
        list of (x, y) tuples. y is always ~0.0 (ground level).
    """
    rng = np.random.default_rng(seed)
    targets = []
    for _ in range(n_targets):
        x = rng.uniform(x_range[0], x_range[1])
        y = 0.0  # Ground altitude
        targets.append((float(x), float(y)))
    return targets
