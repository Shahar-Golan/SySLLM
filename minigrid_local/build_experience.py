import csv
import argparse
import os
import random
import sys
from typing import Tuple, Union

import gymnasium as gym
import numpy as np
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from minigrid_local.utils.utilities import get_timestamp, load_config, register_custom_envs
from minigrid_local.utils.text_wrapper import (
    MinigridTextObservationWrapperCoordinates,
    MinigridTextObservationWrapperFull,
)
from minigrid_local.utils.translate_actions import Actions, translate_action
from minigrid.wrappers import FlatObsWrapper

# Constants
EXPERIENCES_DIR_NAME = "experiences"
CSV_HEADER = ["Episode", "Step", "Textual Observation", "Next Action", "Image Filename", "Cumulative Reward"]


def init_env(config: str, run_path: str, max_steps: int) -> Union[VecNormalize, FlatObsWrapper]:
    """
    Initialize the environment with the specified configuration.
    :param config: Path to the run directory containing the configuration
    :param run_path: Path to the run directory containing the configuration and model files
    :param max_steps: Maximum number of steps per episode.
    :return:
    """
    env_kwargs = config["env"].get("env_kwargs", {})
    env_kwargs.update({"max_steps": max_steps, "highlight": False})
    base_env = gym.make(id=config["env"]["env_id"], **env_kwargs, render_mode="rgb_array")

    # Apply the text wrapper
    text_env = MinigridTextObservationWrapperFull(base_env)

    # Apply the flatten observation wrapper
    flat_env = FlatObsWrapper(text_env)

    # Apply normalization if needed
    if config["env"].get("normalize", False):
        vec_env = DummyVecEnv([lambda: flat_env])
        vec_normalize = VecNormalize.load(load_path=f"{run_path}/vec_normalize.pkl", venv=vec_env)
        vec_normalize.training = False
        env = vec_normalize
    else:
        env = flat_env

    return env


def initialize_experience_directory(run_path: str, num_episodes: int, mode: str) -> Tuple[str, str]:
    """
    Create a directory for storing the trajectory data.
    Returns the path to the trajectory directory and the CSV file.
    """
    exp_type = "experience"
    timestamp = get_timestamp()
    experience_id = f"{exp_type}-{timestamp}-ep_{num_episodes}-mode_{mode}"
    experience_dir = os.path.join(run_path, EXPERIENCES_DIR_NAME, experience_id)
    os.makedirs(experience_dir, exist_ok=True)

    # Initialize CSV file
    csv_file_path = os.path.join(experience_dir, f"{exp_type}_steps.csv")
    with open(csv_file_path, "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(CSV_HEADER)

    return experience_dir, csv_file_path


def save_observation_data(
    env,
    obs_text: str,
    act_text: str,
    reward: float,
    ep_num: int,
    ep_step: int,
    trajectory_dir: str,
    csv_file_path: str,
    last: bool = False,
) -> None:
    """
    Save the observation data to the CSV file.
    :param env:
    :param obs_text:
    :param act_text:
    :param reward:
    :param ep_num:
    :param ep_step:
    :param trajectory_dir:
    :param csv_file_path:
    :param last:
    :return:
    """
    step_count = ep_step
    image_filename = f"image_episode_{ep_num}_step_{step_count}.png"
    image_path = os.path.join(trajectory_dir, image_filename)
    Image.fromarray(env.render()).save(image_path)
    if not last:
        with open(csv_file_path, "a", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([ep_num, step_count, obs_text, act_text, image_filename, reward])
    else:
        with open(csv_file_path, "a", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            image_filename = None
            csv_writer.writerow([ep_num, step_count, obs_text, act_text, image_filename, reward])
            # csv_writer.writerow([ep_num, None, "DONE EPISODE", None, None, None])


def build_experience_data(
    run_path: str, save_files: bool = False, num_episodes: int = 10, max_steps: int = 30, mode: str = "optimal"
) -> None:
    """
    Builds experience data by running the specified number of episodes in the environment.
    :param run_path: Path to the run directory containing the configuration and model files.
    :param save_files: If True, saves observations and actions to files.
    :param num_episodes: Number of episodes to run.
    :param max_steps: Maximum number of steps per episode.
    :param mode: Mode of operation, deciding the agent's policy.
    :return:
    """
    config = load_config(os.path.join(run_path, "config.yaml"))
    env = init_env(config=config, run_path=run_path, max_steps=max_steps)
    model = PPO.load(path=os.path.join(run_path, "best_model", "best_model"), env=env)
    experience_dir = None
    csv_file_path = None
    if save_files:
        experience_dir, csv_file_path = initialize_experience_directory(run_path, num_episodes, mode)

    total_reward = 0
    obs_model = env.reset()
    for i in range(num_episodes):
        obs_text = env.get_attr("get_text_observation")[0]()

        ep_num, ep_step = i + 1, 1
        ep_length, ep_reward = 0, 0
        done = False
        while not done:
            # if mode == "color":
            #     if env.door.color == 'purple' or env.door.color == 'blue':
            #         action = env.action_space.sample()
            #     else:
            #         action, _ = model.predict(obs_model, deterministic=True)
            # elif mode == "location":
            #     if key_position[0] < 3:
            #         action = env.action_space.sample()
            #     else:
            #         action, _ = model.predict(obs_model, deterministic=True)
            # elif mode == "random":
            #     action = env.action_space.sample()
            # else:
            #     action, _ = model.predict(obs_model, deterministic=True)
            action, _ = model.predict(obs_model, deterministic=True)
            if mode == "random":
                subset_of_actions = [
                    Actions.left,
                    Actions.right,
                    Actions.forward,
                    Actions.pickup,
                    Actions.toggle,
                    Actions.drop,
                ]
                action = np.array([np.random.choice(subset_of_actions)])
            if mode == "partially_random_0.2":
                if random.random() < 0.2:
                    subset_of_actions = [Actions.left, Actions.right, Actions.forward]
                    action = np.array([np.random.choice(subset_of_actions)])
                else:
                    action, _ = model.predict(obs_model, deterministic=True)
            if mode == "pattern":
                steps_per_row = 10
                row = ep_step // steps_per_row
                step_in_row = ep_step % steps_per_row

                if row % 2 == 0:  # Even rows: move right
                    if step_in_row < 9:
                        action = np.array([Actions.forward])
                    else:
                        action = np.array([Actions.right])  # Turn up at the end of the row
                else:  # Odd rows: move left
                    if step_in_row < 9:
                        action = np.array([Actions.forward])
                    else:
                        action = np.array([Actions.right])  # Turn up at the end of the row
            act_text = translate_action(Actions(action))

            # Save to CSV
            if save_files:
                save_observation_data(
                    env, obs_text, act_text, ep_reward, ep_num, ep_step, experience_dir, csv_file_path
                )

            obs_model, reward, done, info = env.step(action)
            ep_step += 1
            obs_text = env.get_attr("get_text_observation")[0]()

            ep_length += 1
            ep_reward += reward

        # Process and save last observation
        if save_files:
            obs_text, act_text = "DONE EPISODE", None
            save_observation_data(
                env, obs_text, act_text, ep_reward, ep_num, ep_step, experience_dir, csv_file_path, last=True
            )

        print(f"ep_{ep_num}_length: {ep_length}")
        print(f"ep{ep_num}_reward: {ep_reward}")
        total_reward += ep_reward
    print(f"mean_ep_reward: {total_reward / num_episodes}")
    # Video recording not needed for CSV generation
    # record_png_to_mp4(image_folder=experience_dir, fps=5)


def create_experience(run_path: str, num_episodes: int = 50, max_steps: int = 50, mode: str = "optimal") -> None:
    register_custom_envs()

    build_experience_data(run_path=run_path, save_files=True, num_episodes=num_episodes, max_steps=max_steps, mode=mode)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build experience data from a trained MiniGrid run.")
    parser.add_argument("--run-path", required=True, help="Path to the trained run directory")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--mode", default="optimal", help="Policy mode to use while building experience")
    args = parser.parse_args()

    create_experience(run_path=args.run_path, num_episodes=args.num_episodes, max_steps=args.max_steps, mode=args.mode)
