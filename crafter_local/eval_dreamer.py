"""
Crafter DreamerV3 Evaluation Script

Evaluate DreamerV3 agents on Crafter environment.

Environment Required: sysllm_crafter
    conda activate sysllm_crafter
    python -m crafter.eval_dreamer

Dependencies:
    - crafter
    - gym==0.22.0
    - dreamerv3-torch (cloned separately)
    - torch==2.4.1
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import ruamel.yaml as yaml
import torch
from dreamerv3_torch import tools
from dreamerv3_torch.dreamer import Dreamer
from tqdm import tqdm

import crafter_local
from crafter_local.agents.agent_types import AgentType
from crafter_local.agents.config import reward_functions
from crafter_local.agents.recorder import MyRecorder
from crafter_local.utils import description as crafter_description
from crafter_local.utils.action_captioner import ActionCaptioner
from crafter_local.utils.captioner import ObsCaptioner

CSV_HEADER = ["episode", "step", "obs_text", "act_text", "reward", "cumulative_reward"]


def recursive_update(base, update):
    """Recursively update a nested dictionary."""
    for key, value in update.items():
        if isinstance(value, dict) and key in base:
            recursive_update(base[key], value)
        else:
            base[key] = value


def load_config():
    """Load DreamerV3 configuration"""
    config_path = Path("dreamerv3_torch/configs.yaml")
    configs = yaml.safe_load(config_path.read_text())
    config = configs["defaults"].copy()
    recursive_update(config, configs["crafter"])

    # Add Crafter-specific config based on memory
    crafter_config = {
        "dyn_hidden": 1024,  # Large network as per memory
        "dyn_deter": 4096,  # Large network as per memory
        "units": 1024,  # Large network as per memory
        "batch_size": 16,  # From memory
        "batch_length": 64,  # From memory
        "train_ratio": 512,  # From memory
        "size": [64, 64],  # Crafter observation size
        "num_actions": 17,  # Number of actions in Crafter (0-16)
        "action_repeat": 1,  # No frame skipping for Crafter
        "time_limit": 1000,  # Standard episode length
    }
    recursive_update(config, crafter_config)

    # Convert dict to object for attribute access
    class ConfigObject:
        def __init__(self, entries):
            self.__dict__.update(entries)

    return ConfigObject(config)


def evaluate_dreamer(
    checkpoint_dir: str, save_files: bool = True, save_video: bool = True, num_episodes: int = 20, max_steps: int = 300
) -> None:
    reward_agent_type = AgentType.DEFAULT
    chosen_agent = reward_agent_type.name
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    outdir = Path("experience_dir") / f"dreamer_{chosen_agent}" / f"exp_{timestamp}_reward_{reward_agent_type.name}"
    csv_file_path = outdir / "experience_steps.csv"

    # Create environment
    env = crafter_local.Env()
    if save_files:
        env = MyRecorder(
            env=env,
            directory=str(outdir),
            save_stats=save_files,
            save_episode=False,
            save_video=save_video,
            reward_function=None,  # Using default reward function
            max_steps=max_steps,
        )

        # Create CSV file
        with open(csv_file_path, "w", newline="") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(CSV_HEADER)

    # Create and load DreamerV3 agent with proper config
    config = load_config()
    config.device = "cuda" if torch.cuda.is_available() else "cpu"
    if config.device == "cpu":
        print("Warning: Running on CPU, disabling mixed precision and torch.compile")
        config.precision = 32
        config.compile = False

    logger = tools.DummyLogger()
    agent = Dreamer(env.observation_space, env.action_space, config, logger, None)
    checkpoint = torch.load(Path(checkpoint_dir) / "latest.pt", map_location=config.device)
    agent.load_state_dict(checkpoint["agent_state_dict"])
    agent.eval()  # Set to evaluation mode
    agent.to(config.device)

    obs_captioner = ObsCaptioner(env.original_env)
    act_captioner = ActionCaptioner(crafter_description.crafter_actions_map)

    total_reward = 0
    total_achievements = 0
    total_steps = 0

    for ep_num in tqdm(range(1, num_episodes + 1), desc="episode"):
        obs = env.reset()
        done = False
        ep_step = 0
        ep_reward = 0
        obs_text = None
        reward = None
        state = None  # Agent's internal state

        while not done:
            # Get action from DreamerV3
            with torch.no_grad():
                action, state = agent(obs, reset=ep_step == 0, state=state, training=False)
                action = action.cpu().numpy()
            act_text = act_captioner.caption(action)

            if save_files:
                with open(csv_file_path, "a", newline="") as csv_file:
                    csv_writer = csv.writer(csv_file)
                    csv_writer.writerow([ep_num, ep_step, obs_text, act_text, reward, ep_reward])

            obs, reward, done, obs_info = env.step(action)
            obs_text = obs_captioner.caption(obs_info)

            ep_step += 1
            ep_reward += reward

        # Save the last step
        if save_files:
            act_text = None
            with open(csv_file_path, "a", newline="") as csv_file:
                csv_writer = csv.writer(csv_file)
                csv_writer.writerow([ep_num, ep_step, obs_text, act_text, reward, ep_reward])

        ep_achievements = sum(value > 0 for value in obs_info["achievements"].values())
        total_achievements += ep_achievements
        total_reward += ep_reward
        total_steps += ep_step

        print(f"Episode {ep_num}: steps={ep_step}, reward={ep_reward:.2f}, achievements={ep_achievements}")

    # Print summary statistics
    print("\nEvaluation Summary:")
    print(f"Mean episode reward: {total_reward / num_episodes:.2f}")
    print(f"Mean achievements per episode: {total_achievements / num_episodes:.2f}")
    print(f"Mean steps per episode: {total_steps / num_episodes:.2f}")


if __name__ == "__main__":
    # parser = argparse.ArgumentParser()
    # parser.add_argument("--checkpoint", type=str, required=True, help="Path to DreamerV3 checkpoint directory")
    # parser.add_argument("--episodes", type=int, default=20, help="Number of episodes to evaluate")
    # parser.add_argument("--max-steps", type=int, default=300, help="Maximum steps per episode")
    # parser.add_argument("--no-save", action="store_true", help="Disable saving files and videos")
    # parser.add_argument("--no-video", action="store_true", help="Disable video recording")

    # args = parser.parse_args()

    evaluate_dreamer(
        checkpoint_dir="logdir/crafter/crafter_8env_1k",
        save_files=True,
        save_video=False,
        num_episodes=10,
        max_steps=300,
    )
