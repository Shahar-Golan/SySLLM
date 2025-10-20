from enum import Enum


class AgentType(Enum):
    DEFAULT = "default"
    HUNTER = "hunter"
    SURVIVALIST = "survivalist"
    WOODCUTTER = "woodcutter"
    MINER = "miner"
    SLEEPER = "sleeper"


if __name__ == "__main__":
    # Printing the Enum itself
    print(AgentType.COLLECTOR)
