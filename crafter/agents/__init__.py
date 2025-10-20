"""
Crafter Custom Agents and Callbacks

Custom agent types, reward wrappers, recorders, and callbacks for Crafter experiments.
"""

from .agent_types import AgentType
from .callbacks import AchievementCountCallback
from .custom_callbacks import BuilderRolloutCallback, HunterRolloutCallback
from .custom_rewards import (
    custom_reward_builder,
    custom_reward_explorer,
    custom_reward_hunter,
)
from .recorder import MyRecorder
from .reward_wrapper import RewardWrapper

__all__ = [
    "AgentType",
    "RewardWrapper",
    "MyRecorder",
    "AchievementCountCallback",
    "HunterRolloutCallback",
    "BuilderRolloutCallback",
    "custom_reward_hunter",
    "custom_reward_builder",
    "custom_reward_explorer",
]
