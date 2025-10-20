"""
Crafter Training and Evaluation Module

This module contains code for training and evaluating RL agents on Crafter environment
using Stable-Baselines3 (PPO) and DreamerV3.

Requirements:
    - Environment: sysllm_crafter
    - Key packages: crafter, gym==0.22.0, dreamerv3-torch
    - See: environment_crafter.yml or requirements_crafter.txt

Usage:
    conda activate sysllm_crafter
    python -m crafter.train
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from pathlib import Path

# Package root directory
PACKAGE_ROOT = Path(__file__).parent
PROJECT_ROOT = PACKAGE_ROOT.parent
