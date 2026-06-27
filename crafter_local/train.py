"""
Crafter Training Script

Train PPO agents on Crafter environment using Stable-Baselines3.

Environment Required: sysllm_crafter
    conda activate sysllm_crafter
    python -m crafter.train

Dependencies:
    - crafter
    - gym==0.22.0
    - stable-baselines3
    - wandb
"""

from datetime import datetime
from pathlib import Path

import wandb
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from wandb.integration.sb3 import WandbCallback

import crafter_local
from crafter_local.agents.agent_types import AgentType
from crafter_local.agents.callbacks import AchievementCountCallback
from crafter_local.agents.config import callback_agent_function, reward_functions
from crafter_local.agents.reward_wrapper import RewardWrapper


def train_agent(agent_type: AgentType = AgentType.DEFAULT, wandb_mode: bool = True):
    assert agent_type in AgentType, f"Invalid agent type: {agent_type}"

    env_kwargs = None
    env_kwargs = {
        "area": (64, 64),  # world have 64x64 elems, this is the full grid
        "view": (9, 9),  # the player sees 9x9 elems from the grid. 9x9 is default
        "size": (64, 64),  # resolution if bigger: image in better resolution
        "reward": True,  # if True, the reward is the same as the original game
        "seed": None,
    }

    wrapper_kwargs = {"reward_function": reward_functions.get(agent_type)} if agent_type in reward_functions else {}

    env_id = "CrafterReward-v1"  # Or CrafterNoReward-v1
    models_folder = "trained_agents"
    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    run_name = f"{agent_type.name}-{timestamp}"
    trained_model_path = Path(models_folder) / run_name
    trained_model_path.mkdir(parents=True, exist_ok=True)

    # configure wandb

    n_envs = 8

    run = wandb.init(
        name=run_name,
        project="crafter_training",
        group=env_id,
        config=None,
        sync_tensorboard=True,  # auto-upload sb3's tensorboard metrics
        job_type="train",
        mode="online" if wandb_mode else "disabled",
    )

    env: VecEnv = make_vec_env(
        env_id=env_id,
        n_envs=n_envs,
        env_kwargs=env_kwargs,
        wrapper_class=RewardWrapper,
        wrapper_kwargs=wrapper_kwargs,
    )

    eval_freq = 5e4
    wandb_callback = WandbCallback(model_save_path=str(trained_model_path))
    eval_callback = EvalCallback(
        eval_env=env,
        best_model_save_path=str(Path(trained_model_path) / "best_model"),
        log_path=str(Path(trained_model_path)),
        eval_freq=max(eval_freq // n_envs, 1),  # accounts for n_envs
        n_eval_episodes=20,
        verbose=1,
        deterministic=True,
        render=False,
    )
    # Callback for counting achievements
    achievement_count_callback = AchievementCountCallback()
    callback_list = [eval_callback, wandb_callback, achievement_count_callback]

    # Callbacks for different agents
    if agent_type in callback_agent_function:
        callback_list.append(callback_agent_function[agent_type]())

    callback_list = CallbackList(callback_list)

    # Train PPO model
    print("Training started...")
    model = PPO(
        "CnnPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,  # for vec envs,it actually is n_steps * n_envs
        batch_size=64,
        n_epochs=10,
        ent_coef=0,
        verbose=1,
        tensorboard_log=str(trained_model_path),
    )
    model.learn(
        total_timesteps=1e6,
        callback=callback_list,
    )

    print("Training Finished!")


if __name__ == "__main__":
    train_agent()
