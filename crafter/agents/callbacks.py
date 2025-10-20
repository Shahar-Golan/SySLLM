import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class AchievementCountCallback(BaseCallback):
    """
    Custom callback for logging the total number of achievements unlocked per episode across all vectorized environments.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_achievements = None  # ✅ Initialize later
        self.current_achievements = None  # ✅ Initialize later

    def _on_training_start(self) -> None:
        """
        Runs at the start of training. Initializes storage for multiple environments.
        """
        num_envs = self.training_env.num_envs  # ✅ Now training_env is available
        self.episode_achievements = [[] for _ in range(num_envs)]
        self.current_achievements = [0] * num_envs  # Init per-env tracking

    def _on_step(self) -> bool:
        """
        Runs after every step. Only records achievements at episode end.
        """
        infos = self.locals["infos"]  # ✅ Extract all environments' info
        dones = self.locals["dones"]  # ✅ Extract done flags for all environments

        for env_idx in range(len(infos)):  # ✅ Loop through all vectorized environments
            if dones[env_idx]:  # ✅ Only record when an episode ends
                info = infos[env_idx]

                # ✅ Count how many achievements were completed in this episode
                total_achievements = sum(1 for v in info["achievements"].values() if v > 0)

                # ✅ Store per-env episode achievements
                self.episode_achievements[env_idx].append(total_achievements)

        return True  # Continue training

    def _on_rollout_end(self) -> None:
        """
        Runs at the end of a rollout (after collecting multiple episodes).
        Logs the average number of achievements unlocked per episode across all vectorized environments.
        """
        if self.episode_achievements is None:
            return  # ✅ Prevent errors if callback is run before training starts

        # ✅ Flatten all episode achievements from all environments
        all_achievements = [ach for env_ach in self.episode_achievements for ach in env_ach]

        if all_achievements:
            avg_achievements = np.mean(all_achievements)

            # ✅ Log to SB3's logger (ensures compatibility with TensorBoard & wandb)
            self.logger.record("rollout/ep_achv_mean", avg_achievements)

        # ✅ Reset achievements for the next rollout
        self.episode_achievements = [[] for _ in range(self.training_env.num_envs)]
