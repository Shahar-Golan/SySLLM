import argparse
import csv
import os
import sys
from datetime import datetime
from pathlib import Path

import crafter
import cv2
import numpy as np
import tqdm
from stable_baselines3 import PPO
from tqdm import tqdm

from crafter_local.agents.agent_types import AgentType
from crafter_local.agents.config import reward_functions
from crafter_local.agents.recorder import MyRecorder
from crafter_local.utils import description as crafter_description
from crafter_local.utils.action_captioner import ActionCaptioner
from crafter_local.utils.captioner import ObsCaptioner

os.environ["CUDA_VISIBLE_DEVICES"] = "1"


CSV_HEADER = ["episode", "step", "obs_text", "act_text", "reward", "cummulative_reward", "image_path"]


def create_experience(save_files=True, save_video=False, rand_agent=False, num_episodes=1) -> None:
    # chosen_agent = "DEFAULT-250227_204913"
    reward_agent_type = AgentType.DEFAULT
    chosen_agent = reward_agent_type.name
    # model_path = Path("trained_agents/DEFAULT-250227_204913/best_model/best_model.zip")
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    if rand_agent:
        chosen_agent = "RANDOM"
    outdir = Path("experience_dir") / chosen_agent / f"exp_{timestamp}_reward_{reward_agent_type.name}"

    # Create images directory
    images_dir = outdir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    csv_file_path = outdir / "experience_steps.csv"

    env = crafter.Env()
    model_path = Path("trained_agents_crafter/DEFAULT-260623_152230/best_model/best_model.zip")
    model = PPO.load(str(model_path))
    if save_files:
        env = MyRecorder(
            env=env,
            directory=str(outdir),
            save_stats=save_files,
            save_episode=False,
            save_video=save_video,
            reward_function=reward_functions.get(reward_agent_type),
            max_steps=1000,
        )
        # Load the trained model
        with open(csv_file_path, "w", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(CSV_HEADER)

    obs_captioner = ObsCaptioner(env.original_env)
    act_captioner = ActionCaptioner(crafter_description.crafter_actions_map)

    total_reward, total_achievement_events, total_steps = 0, 0, 0
    all_rewards = []  # Store all rewards for calculating standard deviation
    all_unique_achievements_per_episode = []  # Store unique achievements per episode
    all_achievement_events_per_episode = []  # Store total achievement events per episode
    all_unique_achievements = set()  # Track all unique achievements across all episodes

    for ep_num in tqdm(range(1, num_episodes + 1), desc="episode"):
        obs = env.reset()
        done = False
        ep_step, ep_reward = 0, 0
        obs_text, reward = None, None
        episode_unique_achievements = set()  # Track unique achievements in this episode
        episode_achievement_events = 0  # Track total achievement events in this episode

        while not done:
            random_action = env.action_space.sample()
            if rand_agent:
                action = random_action
            else:
                action, _ = model.predict(obs, deterministic=True)
            act_text = act_captioner.caption(action)
            if save_files:
                # Save the observation image
                image_id = f"ep_{ep_num}_step_{ep_step}.png"
                image_path = images_dir / image_id
                cv2.imwrite(str(image_path), cv2.cvtColor(obs, cv2.COLOR_RGB2BGR))

                with open(csv_file_path, "a", newline="") as csv_file:
                    csv_writer = csv.writer(csv_file)
                    csv_writer.writerow([ep_num, ep_step, obs_text, act_text, reward, ep_reward, str(image_path)])
            obs, reward, done, obs_info = env.step(action)
            obs_text = obs_captioner.caption(obs_info)
            print(obs_text)
            ep_step += 1
            ep_reward += reward

            # Track achievements if present in obs_info
            if "achievements" in obs_info:
                # Track unique achievements in this episode
                new_achievements = {
                    name
                    for name, value in obs_info["achievements"].items()
                    if value > 0 and name not in episode_unique_achievements
                }
                episode_unique_achievements.update(new_achievements)

                # Count all achievement events in this step
                achievement_events_in_step = sum(1 for name, value in obs_info["achievements"].items() if value > 0)
                episode_achievement_events += achievement_events_in_step

        # Save the last step
        if save_files:
            act_text = None
            with open(csv_file_path, "a", newline="") as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow([ep_num, ep_step, obs_text, act_text, reward, ep_reward, image_id])

        # Update statistics
        all_rewards.append(ep_reward)
        all_unique_achievements.update(episode_unique_achievements)
        all_unique_achievements_per_episode.append(len(episode_unique_achievements))
        all_achievement_events_per_episode.append(episode_achievement_events)

        total_reward += ep_reward
        total_achievement_events += episode_achievement_events
        total_steps += ep_step

        print(
            f"ep_{ep_num}_length: {ep_step}_reward: {ep_reward}_unique_achievements: {len(episode_unique_achievements)}_total_achievement_events: {episode_achievement_events}"
        )

    # Calculate summary statistics
    mean_reward = np.mean(all_rewards)
    std_reward = np.std(all_rewards)
    mean_unique_achievements = np.mean(all_unique_achievements_per_episode)
    mean_achievement_events = np.mean(all_achievement_events_per_episode)
    mean_steps = total_steps / num_episodes

    print(f"\nEvaluation Summary:")
    print(f"  Mean reward: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"  Mean steps: {mean_steps:.1f}")
    print(f"  Mean unique achievements per episode: {mean_unique_achievements:.2f}")
    print(f"  Mean achievement events per episode: {mean_achievement_events:.2f}")
    print(f"  Total unique achievements across all episodes: {len(all_unique_achievements)}")

    return {
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "mean_steps": mean_steps,
        "mean_unique_achievements": mean_unique_achievements,
        "mean_achievement_events": mean_achievement_events,
        "total_unique_achievements": len(all_unique_achievements),
        "achievements": list(all_unique_achievements),
        "episode_rewards": all_rewards,
        "episode_steps": total_steps / num_episodes,
        "episode_unique_achievements": all_unique_achievements_per_episode,
        "episode_achievement_events": all_achievement_events_per_episode,
    }


if __name__ == "__main__":
    create_experience()
