"""
MiniGrid Training Script

Train PPO agents on MiniGrid environments using Stable-Baselines3.

Environment Required: sysllm_minigrid
    conda activate sysllm_minigrid
    python -m minigrid.train

Dependencies:
    - gymnasium
    - minigrid
    - stable-baselines3
    - wandb
"""

import os
from typing import Any, Dict

import gymnasium as gym
import wandb
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecNormalize, VecVideoRecorder
from torch import nn
from wandb.integration.sb3 import WandbCallback

import minigrid_local
from minigrid_local.utils.constants import wrapper_mapping
from minigrid_local.utils.utilities import get_timestamp, register_custom_envs, save_config
from minigrid.wrappers import FlatObsWrapper

# # Custom CNN-based feature extractor
# class MiniGridCNN(BaseFeaturesExtractor):
#     def __init__(self, observation_space, features_dim=64):
#         super().__init__(observation_space, features_dim)
#         n_input_channels = observation_space.shape[2]  # Channels in observation (e.g., 3 for RGB)
#         self.cnn = nn.Sequential(
#             nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),
#             nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(),
#             nn.Flatten(),
#             nn.Linear(64 * observation_space.shape[0] * observation_space.shape[1], features_dim),
#             nn.ReLU()
#         )

#     def forward(self, observations):
#         return self.cnn(observations)


# # Register custom feature extractor in SB3 policy
# policy_kwargs = dict(
#     features_extractor_class=MiniGridCNN,
#     features_extractor_kwargs=dict(features_dim=64),
# )


def record_final_model(
    config: Dict[str, Any], model, video_folder: str, num_episodes: int = 5, name_prefix: str = "post_train_video"
) -> None:
    """
    Records the final trained model's performance over a specified number of episodes and saves the videos.

    :param config: Configuration dictionary with environment settings and other parameters.
    :param model: The trained model to be evaluated and recorded.
    :param video_folder: The folder where the videos will be saved.
    :param num_episodes: The number of episodes to record. Defaults to 5.
    :param name_prefix: The prefix for the video file names. Defaults to 'post_train_video'.
    :return: None
    """
    env = make_vec_env(
        env_id=config["env"]["env_id"],
        n_envs=1,
        env_kwargs=config["env"].get("env_kwargs", {}),
        wrapper_class=wrapper_mapping[config["env"]["wrapper_class"]],
    )
    max_steps = 300  # max_steps to be adjusted

    env = VecVideoRecorder(
        env,
        video_folder=video_folder,
        record_video_trigger=lambda x: True,
        video_length=max_steps * num_episodes,
        name_prefix=name_prefix,
    )
    obs = env.reset()
    for _ in range(num_episodes):
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action)
            if reward > 0:
                print(f"Reward: {reward}")
    env.close()


def train_agent(config: Dict[str, Any]) -> None:
    """
    Trains a reinforcement learning agent using the configuration provided, saving models and optionally recording videos.

    :param config: A dictionary containing the configuration settings for the environment, model, and training process.
    :return: None
    """

    run = wandb.init(
        # name=run_name,
        project=config["run"]["env"],
        config=config,
        sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
        # monitor_gym=True,  # auto-upload the videos of agents playing the game
        mode=config["run"]["wandb_track"],
    )
    timestamp = get_timestamp()
    run_path = f"run-{timestamp}-{run.id}-{run.name}"
    # config = wandb.config
    config["run"]["run_id"] = run.id
    config["run"]["run_name"] = run.name
    save_config(config=config, filename=f"wandb_models_logs/{config['run']['env']}/{run_path}/config.yaml")

    env = make_vec_env(
        env_id=config["env"]["env_id"],
        n_envs=config["env"]["n_envs"],
        env_kwargs=config["env"].get("env_kwargs", {}),
        wrapper_class=wrapper_mapping[config["env"]["wrapper_class"]],
    )

    if config["env"].get("normalize", False):
        env = VecNormalize(
            env,
            norm_obs=config["env"]["normalize_kwargs"]["norm_obs"],
            norm_reward=config["env"]["normalize_kwargs"]["norm_reward"],
        )

    video_length = 200  # This is for number of steps for a single environment
    steps_per_video = (config["run"]["total_timesteps"] // config["env"]["n_envs"] // 3) - video_length
    if steps_per_video < 0:
        raise ValueError("The calculated number of steps_per_video is negative.")

    # Need to revise this part
    if config["run"]["record_training_videos"]:
        env = VecVideoRecorder(
            venv=env,
            video_folder=f"wandb_models_logs/{config['run']['env']}/{run_path}/training_videos",
            record_video_trigger=lambda step: step != 0 and step % steps_per_video == 0,
            video_length=video_length,  # Set this to the max length of your episodes
            name_prefix="minigrid_video",
        )

    model = PPO(
        # policy=config['hyperparameters']['policy'],
        env=env,
        # device="mps",
        tensorboard_log=f"wandb_models_logs/{config['run']['env']}/{run_path}",
        # policy_kwargs=policy_kwargs,
        **config["hyperparameters"],
    )

    print("Training started...")
    model_save_path = f"wandb_models_logs/{config['run']['env']}/{run_path}"
    wandb_callback = WandbCallback(model_save_path=model_save_path)
    eval_callback = EvalCallback(
        eval_env=env,
        best_model_save_path=os.path.join(model_save_path, "best_model"),
        log_path=os.path.join(model_save_path, "best_model"),
        eval_freq=5000,
        n_eval_episodes=100,
        verbose=1,
        deterministic=True,
        render=False,
    )

    model.learn(
        total_timesteps=config["run"]["total_timesteps"],
        callback=[eval_callback, wandb_callback],
    )

    print("Training Finished!")
    if config["env"].get("normalize", False):
        env.save(f"wandb_models_logs/{config['run']['env']}/{run_path}/vec_normalize.pkl")
    env.close()

    if config["run"]["record_final_video"]:
        record_final_model(config, model, f"wandb_models_logs/{config['run']['env']}/{run_path}")

    run.finish()


def run_unlock_exp() -> None:
    """
    Runs a series of reinforcement learning experiments on different MiniGrid environments
    with various configurations and trains agents accordingly.

    :return: None
    """
    register_custom_envs()
    print("Experiment started...")

    config_minigrid_unlock = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-Unlock-v0",
            "seed": 1,
            "total_timesteps": 6e5,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-Unlock-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 128,
            "batch_size": 64,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.0,
            "learning_rate": 1e-4,
            "clip_range": 0.2,
            "seed": 1,
        },
    }

    config_minigrid_unlock_shortsighted_3 = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-Unlock-v0",
            "seed": 1,
            "total_timesteps": 3e5,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-Unlock-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
            "env_kwargs": {"agent_view_size": 3},
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 128,
            "batch_size": 64,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.001,
            "learning_rate": 1e-4,
            "clip_range": 0.2,
            "seed": 1,
        },
    }

    config_minigrid_exploring_unlock = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-ExploreUnlock-v0",
            "seed": 1,
            "total_timesteps": 1e6,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": True,
        },
        "env": {
            "env_id": "MiniGrid-ExploreUnlock-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
        },
        "hyperparameters": {
            # "normalize": True,
            "policy": "MlpPolicy",
            "n_steps": 128,
            "batch_size": 64,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.01,
            "learning_rate": 1e-4,
            "clip_range": 0.2,
            "seed": 1,
        },
    }

    # config_minigrid_seq_unlock = {
    #     "run": {
    #         "algo": "PPO",
    #         "env": "MiniGrid-SeqUnlock-v0",
    #         "seed": 1,
    #         "total_timesteps": 2e6,  # total_timesteps is like n_timesteps
    #         "wandb_track": "online",  # "online" or "disabled"
    #         "record_training_videos": True,
    #         'record_final_video': True,
    #     },
    #     "env": {
    #         "env_id": "MiniGrid-SeqUnlock-v0",
    #         "wrapper_class": "FlatObsWrapper",
    #         "n_envs": 8,  # number of parallel environments
    #     },
    #     "hyperparameters": {
    #         # "normalize": True,
    #         "policy": "MlpPolicy",
    #         "n_steps": 256,
    #         "batch_size": 128,
    #         "gae_lambda": 0.95,
    #         "gamma": 0.99,
    #         "n_epochs": 12,
    #         "ent_coef": 0.01,
    #         "learning_rate": 1e-5,
    #         "clip_range": 0.2,
    #         "seed": 1,
    #     }

    config_minigrid_mod_grid_unlock = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-ModGridUnlock-v0",
            "seed": 1,
            "total_timesteps": 3e6,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-ModGridUnlock-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
            "env_kwargs": {"agent_view_size": 11, "room_size": 10},
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 512,
            "batch_size": 64,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.005,
            "learning_rate": 1e-4,
            "clip_range": 0.2,
            "seed": 1,
        },
    }

    config_minigrid_mod_grid_unlock_shortsighted = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-ModGridUnlock-v0",
            "seed": 1,
            "total_timesteps": 2e6,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-ModGridUnlock-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
            "env_kwargs": {"agent_view_size": 3, "room_size": 10},
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 512,
            "batch_size": 64,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.01,
            "learning_rate": 1e-4,
            "clip_range": 0.2,
            "seed": 1,
        },
    }

    config_minigrid_mod_grid_unlock_shortsighted_5 = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-ModGridUnlock-v0",
            "seed": 1,
            "total_timesteps": 5e5,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-ModGridUnlock-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
            "env_kwargs": {"agent_view_size": 5, "room_size": 10},
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 512,
            "batch_size": 64,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.001,
            "learning_rate": 1e-4,
            "clip_range": 0.2,
            "seed": 1,
        },
    }

    train_agent(config=config_minigrid_mod_grid_unlock_shortsighted_5)


# def run_red_blue_exp():
#     register_custom_envs()
#     print("Experiment started...")
#
#     config_minigrid_red_blue = {
#         "run": {
#             "algo": "PPO",
#             "env": "MiniGrid-RedBlueDoors-6x6-v0",
#             "seed": 1,
#             "total_timesteps": 3e6,  # total_timesteps = n_timesteps
#             "wandb_track": "online",  # "online" or "disabled"
#             "record_training_videos": False,
#             'record_final_video': False,
#         },
#         "env": {
#             "env_id": "MiniGrid-RedBlueDoors-6x6-v0",
#             "wrapper_class": "FlatObsWrapper",
#             "n_envs": 8,  # number of parallel environments
#             "normalize": True,
#             "normalize_kwargs": {
#                 "norm_obs": True,
#                 "norm_reward": False,
#             },
#         },
#         "hyperparameters": {
#             "policy": "MlpPolicy",
#             "n_steps": 512,
#             "batch_size": 64,
#             "gae_lambda": 0.95,
#             "gamma": 0.99,
#             "n_epochs": 10,
#             "ent_coef": 0.001,
#             "learning_rate": 2.5e-4,
#             "clip_range": 0.2,
#             "seed": 1,
#
#         }
#     }
#
#     train_agent(config=config_minigrid_red_blue)


def run_lava_gap():
    register_custom_envs()
    print("Experiment started...")

    config_minigrid_lava_gap = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-LavaGapS7-v0",
            "seed": 1,
            "total_timesteps": 1e6,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-LavaGapS7-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 8,  # number of parallel environments
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 1024,
            "batch_size": 128,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 10,
            "ent_coef": 0.001,
            "learning_rate": 1e-4,
            "clip_range": 0.1,
            "seed": 1,
        },
    }

    train_agent(config=config_minigrid_lava_gap)


def run_dynamic_obstacles():
    register_custom_envs()
    print("Experiment started...")

    config_minigrid_dynamic_obstacles = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-Dynamic-Obstacles-16x16-v0",
            "seed": 1,
            "total_timesteps": 2e6,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-Dynamic-Obstacles-8x8-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 16,  # number of parallel environments
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 2048,
            "batch_size": 256,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 30,
            "ent_coef": 0.01,
            "learning_rate": 1e-4,
            "clip_range": 0.1,
            "seed": 1,
        },
    }

    train_agent(config=config_minigrid_dynamic_obstacles)


def run_crossing():
    register_custom_envs()
    print("Experiment started...")

    config_minigrid_crossing = {
        "run": {
            "algo": "PPO",
            "env": "MiniGrid-SimpleCrossingS11N5-v0",
            "seed": 1,
            "total_timesteps": 1.2e6,  # total_timesteps = n_timesteps
            "wandb_track": "online",  # "online" or "disabled"
            "record_training_videos": False,
            "record_final_video": False,
        },
        "env": {
            "env_id": "MiniGrid-SimpleCrossingS11N5-v0",
            "wrapper_class": "FlatObsWrapper",
            "n_envs": 16,  # number of parallel environments
            "normalize": True,
            "normalize_kwargs": {
                "norm_obs": True,
                "norm_reward": False,
            },
        },
        "hyperparameters": {
            "policy": "MlpPolicy",
            "n_steps": 2048,
            "batch_size": 256,
            "gae_lambda": 0.95,
            "gamma": 0.99,
            "n_epochs": 20,
            "ent_coef": 0.01,
            "learning_rate": 1e-4,
            "clip_range": 0.1,
            "seed": 1,
        },
    }

    train_agent(config=config_minigrid_crossing)


if __name__ == "__main__":
    # run_unlock_exp()
    # run_red_blue_exp()
    # run_lava_gap()
    run_dynamic_obstacles()
    # run_crossing()
