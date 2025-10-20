import os

import yaml
from datetime import datetime

import gymnasium as gym
from gymnasium import spaces
from minigrid.wrappers import FlatObsWrapper

from stable_baselines3.common.callbacks import BaseCallback

# from minigrid_language_wrapper.text_wrapper import MinigridTextObservationWrapper
from envs.text_wrapper import MinigridTextObservationWrapperCoordinates


# Need to revise this code
class MyLoggerCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(MyLoggerCallback, self).__init__(verbose)
        self.episode_count = 0  # Initialize the episode count

    def _on_step(self) -> bool:
        # Increment the episode count whenever an episode ends
        print(self.locals)
        if 'episode' in self.locals:
            self.episode_count += 1
            self.logger.record('episode/count', self.episode_count, exclude='stdout')
        return True


def get_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_config(config, filename='config.yaml'):
    # Extract the directory path from the full filename path
    dir_path = os.path.dirname(filename)

    # Create the directory if it doesn't exist
    if dir_path:  # directory path could be empty string if filename doesn't include a path
        os.makedirs(dir_path, exist_ok=True)

    with open(filename, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def load_config(filename='config.yaml'):
    with open(filename, 'r') as f:
        config = yaml.safe_load(f)
    return config


def register_custom_envs():
    gym.register(
        id='MiniGrid-SeqUnlock-v0',
        entry_point='envs.unlocked_modified_envs:SeqUnlockEnv',
    )
    gym.register(
        id='MiniGrid-ExploreUnlock-v0',
        entry_point='envs.unlocked_modified_envs:ExploreUnlockEnv',
    )
    gym.register(
        id='MiniGrid-ModGridUnlock-v0',
        entry_point='envs.advanced_unlocked_custom:ModGridUnlockEnv',
    )


class FlatAndTextWrapper(FlatObsWrapper):
    def __init__(self, env, *args, **kwargs):
        env = MinigridTextObservationWrapperCoordinates(env)
        super().__init__(env, *args, **kwargs)
        self.observation_space = spaces.Dict({
            'image': env.observation_space,
            'text': spaces.Text(max_length=4096)
        })

    def observation(self, obs):
        modified_obs = {'text': obs['text'], 'flat': super().observation(obs)}
        return modified_obs


def find_key_position(env):
    grid = env.unwrapped.grid
    for i in range(grid.width):
        for j in range(grid.height):
            cell = grid.get(i, j)
            if cell:
                if cell.type == 'key':
                    key_position = (i, j)
                    return key_position
