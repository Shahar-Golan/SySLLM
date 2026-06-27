import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class HunterRolloutCallback(BaseCallback):
    """
    Custom callback that tracks Hunter-specific combat achievements during training rollouts.
    Logs total zombie/skeleton kills and weapon crafting achievements per episode.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_metrics = None  # Will be initialized later

    def _on_training_start(self) -> None:
        """
        Runs at the start of training. Initializes storage for multiple environments.
        """
        num_envs = self.training_env.num_envs  # ✅ Now training_env is available
        self.episode_metrics = [[] for _ in range(num_envs)]  # ✅ Store per-env episode metrics

    def _on_step(self) -> bool:
        """
        Runs after every step. Only records metrics at episode end.
        """
        infos = self.locals["infos"]  # ✅ Extract all environments' info
        dones = self.locals["dones"]  # ✅ Extract done flags for all environments

        for env_idx in range(len(infos)):  # ✅ Loop through all vectorized environments
            if dones[env_idx]:  # ✅ Only record when an episode ends
                info = infos[env_idx]

                # ✅ Track combat-related achievements
                zombie_kills = info["achievements"].get("defeat_zombie", 0)
                skeleton_kills = info["achievements"].get("defeat_skeleton", 0)

                # ✅ Track weapon crafting achievements
                weapon_crafts = sum(
                    info["achievements"].get(weapon, 0)
                    for weapon in [
                        "make_wood_sword",
                        "make_stone_sword",
                        "make_iron_sword",
                    ]
                )

                # ✅ Store per-env episode metrics
                self.episode_metrics[env_idx].append((zombie_kills, skeleton_kills, weapon_crafts))

        return True  # ✅ Continue training

    def _on_rollout_end(self) -> None:
        """
        Runs at the end of a rollout (after collecting multiple episodes).
        Logs the average number of zombie kills, skeleton kills, and weapons crafted per episode.
        """
        if self.episode_metrics is None:
            return  # ✅ Prevent errors if callback is run before training starts

        # ✅ Flatten all episode metrics from all environments
        all_zombie_kills = [m[0] for env in self.episode_metrics for m in env]
        all_skeleton_kills = [m[1] for env in self.episode_metrics for m in env]
        all_weapon_crafts = [m[2] for env in self.episode_metrics for m in env]

        if all_zombie_kills:
            self.logger.record("rollout/hunter/ep_zombie_kills_mean", np.mean(all_zombie_kills))
            self.logger.record("rollout/hunter/ep_skeleton_kills_mean", np.mean(all_skeleton_kills))
            self.logger.record("rollout/hunter/ep_weapon_crafts_mean", np.mean(all_weapon_crafts))

        # ✅ Reset metrics for the next rollout
        self.episode_metrics = [[] for _ in range(self.training_env.num_envs)]


class WoodcutterRolloutCallback(BaseCallback):
    """
    Custom callback that tracks Woodcutter-specific metrics during training rollouts.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_metrics = None

    def _on_training_start(self) -> None:
        num_envs = self.training_env.num_envs
        self.episode_metrics = [[] for _ in range(num_envs)]

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for env_idx in range(len(infos)):
            if dones[env_idx]:
                info = infos[env_idx]

                # Track wood-related achievements
                wood_collected = info["achievements"].get("collect_wood", 0)
                saplings_collected = info["achievements"].get("collect_sapling", 0)
                trees_planted = info["achievements"].get("place_plant", 0)
                tables_placed = info["achievements"].get("place_table", 0)
                wood_items_crafted = sum(
                    info["achievements"].get(item, 0) for item in ["make_wood_pickaxe", "make_wood_sword"]
                )

                # Store metrics
                self.episode_metrics[env_idx].append(
                    (wood_collected, saplings_collected, trees_planted, tables_placed, wood_items_crafted)
                )

        return True

    def _on_rollout_end(self) -> None:
        if self.episode_metrics is None:
            return

        all_wood = [m[0] for env in self.episode_metrics for m in env]
        all_saplings = [m[1] for env in self.episode_metrics for m in env]
        all_trees_planted = [m[2] for env in self.episode_metrics for m in env]
        all_tables = [m[3] for env in self.episode_metrics for m in env]
        all_wood_items = [m[4] for env in self.episode_metrics for m in env]

        if all_wood:
            self.logger.record("rollout/woodcutter/ep_wood_collected_mean", np.mean(all_wood))
            self.logger.record("rollout/woodcutter/ep_saplings_collected_mean", np.mean(all_saplings))
            self.logger.record("rollout/woodcutter/ep_trees_planted_mean", np.mean(all_trees_planted))
            self.logger.record("rollout/woodcutter/ep_tables_placed_mean", np.mean(all_tables))
            self.logger.record("rollout/woodcutter/ep_wood_items_crafted_mean", np.mean(all_wood_items))

        self.episode_metrics = [[] for _ in range(self.training_env.num_envs)]


class MinerRolloutCallback(BaseCallback):
    """
    Custom callback that tracks Miner-specific metrics during training rollouts.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_metrics = None

    def _on_training_start(self) -> None:
        num_envs = self.training_env.num_envs
        self.episode_metrics = [[] for _ in range(num_envs)]

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for env_idx in range(len(infos)):
            if dones[env_idx]:
                info = infos[env_idx]

                # Track mining-related achievements
                stone_collected = info["achievements"].get("collect_stone", 0)
                coal_collected = info["achievements"].get("collect_coal", 0)
                iron_collected = info["achievements"].get("collect_iron", 0)
                diamond_collected = info["achievements"].get("collect_diamond", 0)
                pickaxes_crafted = sum(
                    info["achievements"].get(item, 0)
                    for item in ["make_wood_pickaxe", "make_stone_pickaxe", "make_iron_pickaxe"]
                )

                # Store metrics
                self.episode_metrics[env_idx].append(
                    (stone_collected, coal_collected, iron_collected, diamond_collected, pickaxes_crafted)
                )

        return True

    def _on_rollout_end(self) -> None:
        if self.episode_metrics is None:
            return

        all_stone = [m[0] for env in self.episode_metrics for m in env]
        all_coal = [m[1] for env in self.episode_metrics for m in env]
        all_iron = [m[2] for env in self.episode_metrics for m in env]
        all_diamond = [m[3] for env in self.episode_metrics for m in env]
        all_pickaxes = [m[4] for env in self.episode_metrics for m in env]

        if all_stone:
            self.logger.record("rollout/miner/ep_stone_collected_mean", np.mean(all_stone))
            self.logger.record("rollout/miner/ep_coal_collected_mean", np.mean(all_coal))
            self.logger.record("rollout/miner/ep_iron_collected_mean", np.mean(all_iron))
            self.logger.record("rollout/miner/ep_diamond_collected_mean", np.mean(all_diamond))
            self.logger.record("rollout/miner/ep_pickaxes_crafted_mean", np.mean(all_pickaxes))

        self.episode_metrics = [[] for _ in range(self.training_env.num_envs)]


class SleeperRolloutCallback(BaseCallback):
    """
    Custom callback that tracks Sleeper-specific metrics during training rollouts.
    """

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_metrics = None

    def _on_training_start(self) -> None:
        num_envs = self.training_env.num_envs
        self.episode_metrics = [[] for _ in range(num_envs)]

    def _on_step(self) -> bool:
        infos = self.locals["infos"]
        dones = self.locals["dones"]

        for env_idx in range(len(infos)):
            if dones[env_idx]:
                info = infos[env_idx]

                # Track sleep-related metrics
                wake_ups = info["achievements"].get("wake_up", 0)

                # Calculate average energy level maintained throughout episode
                # This would require tracking energy at every step, which is complex
                # For simplicity, we'll just use the final energy level
                final_energy = info["inventory"]["energy"]

                # Store metrics
                self.episode_metrics[env_idx].append((wake_ups, final_energy))

        return True

    def _on_rollout_end(self) -> None:
        if self.episode_metrics is None:
            return

        all_wake_ups = [m[0] for env in self.episode_metrics for m in env]
        all_final_energy = [m[1] for env in self.episode_metrics for m in env]

        if all_wake_ups:
            self.logger.record("rollout/sleeper/ep_wake_ups_mean", np.mean(all_wake_ups))
            self.logger.record("rollout/sleeper/ep_final_energy_mean", np.mean(all_final_energy))

        self.episode_metrics = [[] for _ in range(self.training_env.num_envs)]
