def custom_reward_hunter(info, reward, prev_info):
    """Reward function for the Hunter agent, encouraging combat and weapon crafting."""

    # Reward every time a new zombie is defeated
    if info["achievements"]["defeat_zombie"] > prev_info["achievements"]["defeat_zombie"]:
        reward += 3.0

    # Reward every time a new skeleton is defeated
    if info["achievements"]["defeat_skeleton"] > prev_info["achievements"]["defeat_skeleton"]:
        reward += 3.0

    # Reward crafting weapons only when first crafted
    for weapon in ["make_wood_sword", "make_stone_sword", "make_iron_sword"]:
        if info["achievements"][weapon] > prev_info["achievements"].get(weapon, 0):
            reward += {
                "make_wood_sword": 2.0,
                "make_stone_sword": 3.0,
                "make_iron_sword": 4.0,
            }[weapon]

    return reward


def custom_reward_woodcutter(info, reward, prev_info):
    """
    Balanced reward function for a Woodcutter agent that focuses on wood collection
    and crafting while ensuring robust survival capabilities.
    """
    # CORE WOODCUTTER BEHAVIORS - Primary focus (35% of custom rewards)

    # Wood collection - persistent high reward
    if "wood" in info["inventory"] and "wood" in prev_info["inventory"]:
        wood_gained = info["inventory"]["wood"] - prev_info["inventory"]["wood"]
        if wood_gained > 0:
            reward += 3.0 * wood_gained  # High reward for wood collection

    # Tree management - encourage sustainable forestry
    if info["achievements"]["collect_sapling"] > prev_info["achievements"].get("collect_sapling", 0):
        reward += 2.0  # Good reward for sapling collection

    if info["achievements"]["place_plant"] > prev_info["achievements"].get("place_plant", 0):
        reward += 2.5  # Higher reward for planting trees (sustainable)

    # CRAFTING PROGRESSION - Secondary focus (30% of custom rewards)

    # Infrastructure
    if info["achievements"]["place_table"] > prev_info["achievements"].get("place_table", 0):
        reward += 3.0  # High reward as tables are essential for crafting

    if info["achievements"]["place_furnace"] > prev_info["achievements"].get("place_furnace", 0):
        reward += 1.5  # Useful for advanced progression

    # Basic tools
    if info["achievements"]["make_wood_pickaxe"] > prev_info["achievements"].get("make_wood_pickaxe", 0):
        reward += 2.5  # Important for gathering materials

    if info["achievements"]["make_wood_sword"] > prev_info["achievements"].get("make_wood_sword", 0):
        reward += 2.0  # Useful for protection

    # Advanced tools
    if info["achievements"]["make_stone_pickaxe"] > prev_info["achievements"].get("make_stone_pickaxe", 0):
        reward += 1.5  # Moderate reward for progression

    if info["achievements"]["make_stone_sword"] > prev_info["achievements"].get("make_stone_sword", 0):
        reward += 1.5  # Moderate reward for better protection

    # SURVIVAL MECHANICS - Critical foundation (35% of custom rewards)

    # Basic resources
    if info["achievements"]["collect_stone"] > prev_info["achievements"].get("collect_stone", 0):
        reward += 1.0  # Needed for progression

    # Combat skills
    if info["achievements"]["defeat_zombie"] > prev_info["achievements"].get("defeat_zombie", 0):
        reward += 1.5  # Increased from 1.0 - important for survival

    if info["achievements"]["defeat_skeleton"] > prev_info["achievements"].get("defeat_skeleton", 0):
        reward += 1.5  # Increased from 1.0 - important for survival

    # Health management
    current_health = info["inventory"]["health"]
    prev_health = prev_info["inventory"]["health"]

    # Reward health improvement
    if current_health > prev_health:
        reward += 0.5  # Significant reward for healing

    # Small continuous reward for maintaining good health
    if current_health > 7:
        reward += 0.1

    # Energy management
    if info["achievements"]["wake_up"] > prev_info["achievements"].get("wake_up", 0):
        reward += 1.0  # Important reward for proper sleep cycles

    # Sustenance rewards - check for food/water maintenance
    if "food" in info["inventory"] and "food" in prev_info["inventory"]:
        if info["inventory"]["food"] > 7 and prev_info["inventory"]["food"] <= 7:
            reward += 0.5  # Reward for restoring food

    if "drink" in info["inventory"] and "drink" in prev_info["inventory"]:
        if info["inventory"]["drink"] > 7 and prev_info["inventory"]["drink"] <= 7:
            reward += 0.5  # Reward for restoring water

    # Incremental rewards for wood stockpiling
    if "wood" in info["inventory"]:
        wood_amount = info["inventory"]["wood"]
        # Gradual rewards based on stockpile size
        if wood_amount >= 3:  # Lower threshold for early encouragement
            reward += 0.05 * min(wood_amount, 9)  # Scale up to max inventory (9)

    return reward


def custom_reward_miner(info, reward, prev_info):
    """
    Reward function for the Miner agent, focusing on mining stone, coal, iron, and diamond,
    and crafting the necessary tools.
    """
    # Base materials collection rewards
    if info["achievements"]["collect_stone"] > prev_info["achievements"].get("collect_stone", 0):
        reward += 2.0

    if info["achievements"]["collect_coal"] > prev_info["achievements"].get("collect_coal", 0):
        reward += 3.0

    if info["achievements"]["collect_iron"] > prev_info["achievements"].get("collect_iron", 0):
        reward += 4.0

    if info["achievements"]["collect_diamond"] > prev_info["achievements"].get("collect_diamond", 0):
        reward += 5.0

    # Tool crafting rewards (needed for progression)
    if info["achievements"]["make_wood_pickaxe"] > prev_info["achievements"].get("make_wood_pickaxe", 0):
        reward += 2.0

    if info["achievements"]["make_stone_pickaxe"] > prev_info["achievements"].get("make_stone_pickaxe", 0):
        reward += 3.0

    if info["achievements"]["make_iron_pickaxe"] > prev_info["achievements"].get("make_iron_pickaxe", 0):
        reward += 4.0

    # Infrastructure rewards
    if info["achievements"]["place_table"] > prev_info["achievements"].get("place_table", 0):
        reward += 1.5

    if info["achievements"]["place_furnace"] > prev_info["achievements"].get("place_furnace", 0):
        reward += 2.0

    return reward


def custom_reward_sleeper(info, reward, prev_info):
    """
    Reward function for the Sleeper agent, focusing on proper energy management
    through effective sleep timing and maintaining high energy levels.
    """
    # Reward for waking up after a successful sleep
    if info["achievements"]["wake_up"] > prev_info["achievements"].get("wake_up", 0):
        # Check what the energy level was before sleeping
        prev_energy = prev_info["inventory"]["energy"]
        if prev_energy < 3:  # Was low on energy when decided to sleep (optimal)
            reward += 5.0
        elif prev_energy < 6:  # Medium energy (decent timing)
            reward += 2.0
        else:  # High energy (less efficient sleep)
            reward += 0.5

    # Continuous small rewards for maintaining high energy levels
    curr_energy = info["inventory"]["energy"]
    if curr_energy > 7:  # Near maximum energy
        reward += 0.2
    elif curr_energy > 5:  # Good energy level
        reward += 0.1

    # Small penalty for very low energy
    if curr_energy < 2:
        reward -= 0.1

    # Reward energy improvement (unless from sleeping which is already rewarded)
    energy_diff = info["inventory"]["energy"] - prev_info["inventory"]["energy"]
    if energy_diff > 0 and not info["achievements"]["wake_up"] > prev_info["achievements"].get("wake_up", 0):
        reward += 0.3 * energy_diff

    return reward


def custom_reward_survivalist(info, reward, prev_info):
    """
    Custom reward function for the survivalist agent.
    :param env: The environment.
    :param obs: The observation.
    :param reward: The reward.
    :return: The modified reward.
    """
    # Add custom reward logic here
    return reward
