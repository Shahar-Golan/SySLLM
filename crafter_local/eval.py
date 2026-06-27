import crafter_local
from stable_baselines3 import PPO


def eval_hunter_agent(model, env, episodes=30):
    """Runs the trained model and tracks hunter-specific metrics."""
    zombie_kills, skeleton_kills, weapon_crafts, health_lost = [], [], [], []
    episodes_rewards, episodes_lens = [], []
    for episode in range(episodes):
        obs = env.reset()
        done = False
        ep_reward, ep_len = 0, 0
        ep_zombie_kills, ep_skeleton_kills, ep_weapon_crafts, ep_health_lost = 0, 0, 0, 0
        prev_health = 9  # Initial health

        while not done:
            action, _ = model.predict(obs)
            obs, reward, done, info = env.step(action)

            # ✅ Track combat-related achievements
            ep_zombie_kills = info["achievements"]["defeat_zombie"]
            ep_skeleton_kills = info["achievements"]["defeat_skeleton"]

            # ✅ Track weapon crafting
            ep_weapon_crafts = (
                info["achievements"]["make_wood_sword"]
                + info["achievements"]["make_stone_sword"]
                + info["achievements"]["make_iron_sword"]
            )

            # ✅ Track health lost
            current_health = info["inventory"]["health"]
            ep_health_lost += max(0, prev_health - current_health)
            prev_health = current_health  # Update for next step

            # ✅ Track episode reward and length
            ep_reward += reward
            ep_len += 1

        # Store episode results
        episodes_rewards.append(ep_reward)
        episodes_lens.append(ep_len)
        zombie_kills.append(ep_zombie_kills)
        skeleton_kills.append(ep_skeleton_kills)
        weapon_crafts.append(ep_weapon_crafts)
        health_lost.append(ep_health_lost)

        print(
            f"Episode {episode + 1}: "
            f"Episode Reward={ep_reward:.3f} ,"
            f"Episode Length={ep_len:.3f} ,"
            f"Zombie Kills={ep_zombie_kills}, "
            f"Skeleton Kills={ep_skeleton_kills}, "
            f"Weapon Crafts={ep_weapon_crafts}, "
            f"Health Lost={ep_health_lost}"
        )

    return (
        episodes_lens,
        episodes_rewards,
        zombie_kills,
        skeleton_kills,
        weapon_crafts,
        health_lost,
    )


if __name__ == "__main__":
    # Load the trained model
    model_path = "trained_agents_log/CrafterReward-v1-250220_185600/model.zip"
    model = PPO.load(model_path)

    # Create the environment
    env_kwargs = {
        "area": (64, 64),
        "view": (9, 9),
        "size": (64, 64),
        "reward": True,
        "length": 10000,
        "seed": None,
    }
    env = crafter_local.Env(**env_kwargs)

    # Evaluate the hunter agent
    (
        episodes_lens,
        episodes_rewards,
        zombie_kills,
        skeleton_kills,
        weapon_crafts,
        health_lost,
    ) = eval_hunter_agent(model, env, episodes=10)

    # Print average statistics
    print(
        f"Average Episode Reward: {sum(episodes_rewards) / len(episodes_rewards):.3f}",
        f"Average Episode Length: {sum(episodes_lens) / len(episodes_lens):.3f}",
        f"Average Zombie Kills: {sum(zombie_kills) / len(zombie_kills):.3f}",
        f"Average Skeleton Kills: {sum(skeleton_kills) / len(skeleton_kills):.3f}",
        f"Average Weapon Crafts: {sum(weapon_crafts) / len(weapon_crafts):.3f}",
        f"Average Health Lost: {sum(health_lost) / len(health_lost):.3f}",
    )
