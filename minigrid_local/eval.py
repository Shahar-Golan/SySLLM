import os
import sys
import argparse
from typing import Dict, Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecVideoRecorder, VecNormalize

from minigrid_local.utils.utilities import load_config, register_custom_envs, get_timestamp
from minigrid_local.utils.constants import wrapper_mapping
from minigrid_local.utils.translate_actions import Actions


def eval_agent(best_model_path: str,
               config: Dict[str, Any],
               num_episodes: int = 5,
               record_agent: bool = False,
               video_folder: str = 'eval_videos',
               name_prefix: str = 'eval_video',
               max_steps: int = 50):
    run_path = os.path.dirname(best_model_path.rstrip(os.sep))
    env_kwargs = config['env'].get('env_kwargs', {})
    env_kwargs.update({'max_steps': max_steps})
    env = make_vec_env(
        env_id=config['env']['env_id'],
        # env_id="MiniGrid-Unlock-v0",
        n_envs=1,
        env_kwargs=env_kwargs,
        wrapper_class=wrapper_mapping[config['env']['wrapper_class']],
    )
    # max_steps = 300  # max_steps needs to be adjusted

    if config['env'].get('normalize', False):
        env = VecNormalize.load(load_path=f"{run_path}/vec_normalize.pkl",
                                venv=env)
        env.training = False

    model = PPO.load(path=os.path.join(best_model_path, 'best_model.zip'), env=env)

    if record_agent:
        env = VecVideoRecorder(env, video_folder=run_path + '/' + video_folder,
                               record_video_trigger=lambda x: True, video_length=max_steps * num_episodes,
                               name_prefix=name_prefix + '_' + get_timestamp())
        # num_episodes = 10

    obs = env.reset()

    rewards = []
    lengths = []
    count_failed_episodes = 0
    for i in range(num_episodes):
        done = False
        ep_reward = 0
        ep_len = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            # subset_of_actions = [Actions.left, Actions.right, Actions.forward, Actions.pickup, Actions.toggle,
            #                      Actions.drop]
            # action = np.array([np.random.choice(subset_of_actions)])
            obs, reward, done, _ = env.step(action)
            ep_reward += reward
            ep_len += 1
        print(f"Episode {i + 1} Total Reward: {ep_reward}")
        rewards.append(ep_reward)
        lengths.append(ep_len)
        # Count failed episodes
        if ep_reward <= 0:
            count_failed_episodes += 1
    env.close()

    # Calculate mean and standard deviation
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    mean_length = np.mean(lengths)
    std_length = np.std(lengths)

    print(f"\nMean reward over {num_episodes} episodes: {round(mean_reward,2)}"
          f"\nStandard deviation of reward: {std_reward}"
          f"\nMean length over {num_episodes} episodes: {mean_length}"
          f"\nStandard deviation of length: {std_length}"
          f"\nFailed episodes: {count_failed_episodes}, failed episodes ratio: {count_failed_episodes / num_episodes}"
          f"\nSuccess episodes: {num_episodes - count_failed_episodes}, success episodes ratio: {(num_episodes - count_failed_episodes) / num_episodes} ")

    print(f"\nMean reward over {num_episodes} episodes: {mean_reward:.2f}"
          f"\nStandard deviation of reward: {std_reward:.2f}"
          f"\nMean length over {num_episodes} episodes: {mean_length:.2f}"
          f"\nStandard deviation of length: {std_length:.2f}"
          f"\nFailed episodes: {count_failed_episodes}, failed episodes ratio: {count_failed_episodes / num_episodes:.2f}"
          f"\nSuccess episodes: {num_episodes - count_failed_episodes}, success episodes ratio: {(num_episodes - count_failed_episodes) / num_episodes:.2f}")
    # print(f"\nNo failed episodes evaluation:\n"
    #       f"Mean reward over {num_episodes - count_failed_episodes} "
    #       f"episodes: {total_reward.item() / (num_episodes - count_failed_episodes)}")


def run_eval_agent(best_model_path: str,
                   config_path: str = None,
                   num_episodes: int = 500,
                   record_agent: bool = False,
                   video_folder: str = 'eval_videos',
                   name_prefix: str = 'eval_video',
                   max_steps: int = 70) -> None:
    """
    Register custom environments, load the configuration, and evaluate the agent.
    """
    register_custom_envs()
    if config_path is None:
        run_path = os.path.dirname(best_model_path.rstrip(os.sep))
        config_path = os.path.join(run_path, 'config.yaml')

    config = load_config(config_path)
    eval_agent(best_model_path=best_model_path,
               config=config,
               num_episodes=num_episodes,
               record_agent=record_agent,
               video_folder=video_folder,
               name_prefix=name_prefix,
               max_steps=max_steps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a trained MiniGrid agent.')
    parser.add_argument('--best-model-path', required=True, help='Path to the run best_model directory')
    parser.add_argument('--config-path', default=None, help='Path to the run config.yaml file')
    parser.add_argument('--num-episodes', type=int, default=500)
    parser.add_argument('--record-agent', action='store_true')
    parser.add_argument('--video-folder', default='eval_videos')
    parser.add_argument('--name-prefix', default='eval_video')
    parser.add_argument('--max-steps', type=int, default=70)
    args = parser.parse_args()

    run_eval_agent(best_model_path=args.best_model_path,
                   config_path=args.config_path,
                   num_episodes=args.num_episodes,
                   record_agent=args.record_agent,
                   video_folder=args.video_folder,
                   name_prefix=args.name_prefix,
                   max_steps=args.max_steps)
