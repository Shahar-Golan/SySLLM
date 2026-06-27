"""
Crafter Custom Agents and Callbacks

Custom agent types, reward wrappers, recorders, and callbacks for Crafter experiments.
"""

from .agent_types import AgentType
from .callbacks import AchievementCountCallback
from .custom_callbacks import HunterRolloutCallback
from .custom_rewards import (
    custom_reward_hunter,
    custom_reward_miner,
    custom_reward_woodcutter,
)
from .recorder import MyRecorder
from .reward_wrapper import RewardWrapper

__all__ = [
    "AgentType",
    "RewardWrapper",
    "MyRecorder",
    "AchievementCountCallback",
    "HunterRolloutCallback",
    "custom_reward_hunter",
    "custom_reward_miner",
    "custom_reward_woodcutter",
]
