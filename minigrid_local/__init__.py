"""
MiniGrid Training and Evaluation Module

This module contains code for training and evaluating RL agents on MiniGrid environments
using Stable-Baselines3 (PPO and other algorithms) with Gymnasium.

Requirements:
    - Environment: sysllm_minigrid
    - Key packages: gymnasium, minigrid, stable-baselines3
    - See: environment_minigrid.yml or requirements_minigrid.txt

Usage:
    conda activate sysllm_minigrid
    python -m minigrid.train
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from pathlib import Path

# Package root directory
PACKAGE_ROOT = Path(__file__).parent
PROJECT_ROOT = PACKAGE_ROOT.parent
