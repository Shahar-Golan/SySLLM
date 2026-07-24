from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch
from stable_baselines3 import PPO


def get_critic_value(model: PPO, observation: Any) -> float:
    """
    Ask the PPO critic for V(s), the estimated discounted future return
    from the supplied observation.
    """
    model.policy.set_training_mode(False)

    with torch.no_grad():
        obs_tensor, _ = model.policy.obs_to_tensor(observation)
        value_tensor = model.policy.predict_values(obs_tensor)

    return float(value_tensor.detach().cpu().numpy().reshape(-1)[0])


def get_action_name(env: Any, action: int) -> str:
    """Convert a MiniGrid integer action to a readable name when possible."""
    try:
        return env.unwrapped.actions(action).name
    except Exception:
        return str(action)


def run_episode_with_critic(
    env: Any,
    model: PPO,
    caption_fn: Callable[[Any, int, Any, dict], str] | None = None,
    transition_fn: Callable[[Any, int, Any, dict], str] | None = None,
    seed: int | None = None,
) -> list[dict]:
    """
    Run one inference episode and collect:
      - real environment reward
      - critic value before and after the action
      - TD error
      - cumulative raw reward
      - actual discounted return after the episode
      - optional transition and caption descriptions
    """
    observation, info = env.reset(seed=seed)

    gamma = float(model.gamma)
    cumulative_reward = 0.0
    trajectory: list[dict] = []

    step = 0

    while True:
        # Estimated future cumulative reward from the current state.
        value_before = get_critic_value(model, observation)

        # Actor selects the action.
        action_array, _ = model.predict(
            observation,
            deterministic=True,
        )
        action = int(np.asarray(action_array).reshape(-1)[0])

        # Environment executes the action.
        next_observation, reward, terminated, truncated, info = env.step(action)

        reward = float(reward)
        cumulative_reward += reward

        # A true terminal state has no future return.
        # For a time-limit truncation, bootstrapping may still be meaningful.
        if terminated:
            value_after = 0.0
        else:
            value_after = get_critic_value(model, next_observation)

        # One-step temporal-difference error.
        td_error = reward + gamma * value_after - value_before

        transition = ""
        if transition_fn is not None:
            transition = transition_fn(
                observation,
                action,
                next_observation,
                info,
            )

        caption = ""
        if caption_fn is not None:
            caption = caption_fn(
                observation,
                action,
                next_observation,
                info,
            )

        trajectory.append(
            {
                "step": step,
                "action_id": action,
                "action": get_action_name(env, action),
                "environment_reward": reward,
                "cumulative_reward_so_far": cumulative_reward,
                "critic_value_before": value_before,
                "critic_value_after": value_after,
                "value_change": value_after - value_before,
                "td_error": td_error,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "detected_transition": transition,
                "caption": caption,
            }
        )

        observation = next_observation
        step += 1

        if terminated or truncated:
            break

    # Calculate the actual discounted return G_t for every recorded step.
    #
    # This is calculated backward because the future rewards are only
    # known after the episode has finished.
    actual_return = 0.0

    for row in reversed(trajectory):
        actual_return = (
            row["environment_reward"]
            + gamma * actual_return
        )
        row["observed_discounted_return"] = actual_return

    return trajectory



trajectory = run_episode_with_critic(
    env=env,
    model=model,
    caption_fn=my_captioner,
    transition_fn=my_transition_detector,
)

for row in trajectory:
    print(
        f"Step {row['step']}\n"
        f"Action: {row['action']}\n"
        f"Environment reward: {row['environment_reward']:.3f}\n"
        f"Cumulative reward so far: "
        f"{row['cumulative_reward_so_far']:.3f}\n"
        f"Critic value before: "
        f"{row['critic_value_before']:.3f}\n"
        f"Critic value after: "
        f"{row['critic_value_after']:.3f}\n"
        f"Value change: {row['value_change']:+.3f}\n"
        f"TD error: {row['td_error']:+.3f}\n"
        f"Actual discounted return: "
        f"{row['observed_discounted_return']:.3f}\n"
        f"Detected transition: "
        f"{row['detected_transition']}\n"
        f"Caption: {row['caption']}\n"
    )