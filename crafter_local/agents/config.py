from crafter_local.agents.custom_callbacks import (
    HunterRolloutCallback,
    MinerRolloutCallback,
    SleeperRolloutCallback,
    WoodcutterRolloutCallback,
)
from crafter_local.agents.agent_types import AgentType
from crafter_local.agents.custom_rewards import (
    custom_reward_hunter,
    custom_reward_miner,
    custom_reward_sleeper,
    custom_reward_survivalist,
    custom_reward_woodcutter,
)

# Reward function mappings
reward_functions = {
    # AgentType.DEFAULT: default_reward,
    AgentType.SURVIVALIST: custom_reward_survivalist,
    AgentType.HUNTER: custom_reward_hunter,
    AgentType.WOODCUTTER: custom_reward_woodcutter,
    AgentType.MINER: custom_reward_miner,
    AgentType.SLEEPER: custom_reward_sleeper,
}

# Callback function mappings
callback_agent_function = {
    AgentType.HUNTER: HunterRolloutCallback,
    AgentType.WOODCUTTER: WoodcutterRolloutCallback,
    AgentType.MINER: MinerRolloutCallback,
    AgentType.SLEEPER: SleeperRolloutCallback,
}
