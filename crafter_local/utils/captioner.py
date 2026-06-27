from typing import List, Optional

import crafter_local
import numpy as np


class ObsCaptioner:
    """Generates a natural language summary of the current Crafter game state with spatial awareness."""

    def __init__(self, env: crafter_local.Env):
        # assert isinstance(env, crafter.Env) or isinstance(
        #     env, crafter.Recorder
        # ), "env must be an instance of crafter.Env."
        self.env = env

    def caption(
        self,
        state_info: dict,
        grid_size: Optional[int] = None,
        mask_objects: List[str] = ["grass"],
    ) -> str:
        """
        Generates a summary of the game state with spatial details.

        :param state_info: Dictionary containing state details.
        :param grid_size: Size of the surrounding area to describe (None defaults to player view).
        :param mask_objects: List of objects to omit from the description.
        :param explain_grid: If True, includes a detailed grid explanation.
        :return: Natural language summary of the state.
        """

        inventory = state_info.get("inventory", {})
        achievements = state_info.get("achievements", {})
        semantic_map = state_info.get("semantic", np.zeros((1, 1), dtype=np.uint8))
        player_pos = state_info.get("player_pos", [0, 0])

        # Player facing direction (texture)
        player = self.env._player
        assert player is not None, "Player object not found in the environment."
        texture = player.texture.replace("player-", "")  # Direction the player is facing

        # Object in front of the player
        front_pos = player_pos + player.facing
        if not (0 <= front_pos[0] < self.env._area[0] and 0 <= front_pos[1] < self.env._area[1]):
            front_desc = "wall (out of bounds)"
        else:
            front_material, front_obj = self.env._world[front_pos]
            front_desc = front_obj.__class__.__name__ if front_obj else front_material

        # Inventory Summary (only include collected items)
        inventory_caption = ", ".join([f"{v} {k}" for k, v in inventory.items() if v > 0]) or "empty"

        # Achievements Summary (only display unlocked ones)
        unlocked_achievements = [k for k, v in achievements.items() if v > 0]
        achievements_caption = ", ".join(unlocked_achievements) if unlocked_achievements else "None yet"

        # Grid Summary (now includes relative spatial descriptions)
        grid_caption = GridCaptioner(self.env).caption(semantic_map, player_pos, grid_size, mask_objects, True)

        return (
            f"The player is facing {texture}. "
            f"Inventory: {inventory_caption}. "
            f"Achievements unlocked: {achievements_caption}. "
            f"Nearby objects: {grid_caption}. "
            f"In front of the player: {front_desc}."
        )


class GridCaptioner:
    """Generates either a summarized or full grid-based description of the environment."""

    def __init__(self, env: crafter_local.Env):
        # assert isinstance(env, crafter.Env), "env must be an instance of crafter.Env."
        self.env = env

    def caption(
        self,
        semantic_map: np.ndarray,
        player_pos: List[int],
        grid_size: Optional[int] = None,
        mask_objects: List[str] = None,
        show_full_grid: bool = False,  # New flag to toggle full grid view
    ) -> str:
        """
        Describes the nearby environment with relative positioning or full grid display.

        :param semantic_map: The game's object grid.
        :param player_pos: The player's position.
        :param grid_size: Size of the area around the player to describe.
        :param mask_objects: Objects to exclude from the description.
        :param explain_grid: Whether to provide a structured grid explanation.
        :param show_full_grid: If True, returns a structured grid view.
        :return: A natural language summary or full grid representation.
        """
        if semantic_map is None:
            return "Unknown surroundings."

        mask_objects = mask_objects or []

        # Determine grid size
        if grid_size is None:
            size_x, size_y = self.env._view  # Default player view
        elif grid_size == "all":
            size_x, size_y = self.env._area  # Full environment
        else:
            size_x, size_y = grid_size, grid_size

        half_x, half_y = size_x // 2, size_y // 2
        player_x, player_y = player_pos

        object_descriptions = []
        grid_representation = []  # Stores the full grid when enabled

        for y in range(player_y - half_y, player_y + half_y + 1):
            line_entries = []
            for x in range(player_x - half_x, player_x + half_x + 1):
                if 0 <= x < self.env._area[0] and 0 <= y < self.env._area[1]:
                    material, obj = self.env._world[(x, y)]

                    # Compute relative coordinates
                    dx, dy = x - player_x, player_y - y
                    obj_desc = obj.__class__.__name__ if obj else material

                    # Full grid representation
                    if show_full_grid:
                        if dx == 0 and dy == 0:
                            entry = f"({dx},{dy})=Player"
                        elif material in mask_objects:
                            entry = "G"  # Masked object
                        else:
                            entry = f"({dx},{dy})={obj_desc}"
                        line_entries.append(entry)

                    # Natural language summary (ignore player position)
                    if dx == 0 and dy == 0:
                        continue  # Skip self-reporting player's position

                    if material not in mask_objects:
                        direction = self._describe_relative_position(dx, dy)
                        object_descriptions.append(f"A {obj_desc} is {direction}.")

            if show_full_grid:
                grid_representation.append(", ".join(line_entries))

        # Return full grid if flag is enabled
        if show_full_grid:
            return "\n".join(grid_representation)

        # Return summarized output otherwise
        return " ".join(object_descriptions) if object_descriptions else "Nothing special nearby."

    def _describe_relative_position(self, dx: int, dy: int) -> str:
        """Converts relative (dx, dy) coordinates into natural language."""
        directions = {
            (-1, 0): "to the left",
            (1, 0): "to the right",
            (0, -1): "ahead",
            (0, 1): "behind",
            (-1, -1): "to the left ahead",
            (1, -1): "to the right ahead",
            (-1, 1): "to the left behind",
            (1, 1): "to the right behind",
            (0, 0): "here",
        }
        return directions.get(
            (dx, dy),
            f"{abs(dx)} steps {'right' if dx > 0 else 'left'} and {abs(dy)} steps {'forward' if dy < 0 else 'backward'}",
        )


if __name__ == "__main__":

    env_kwargs = {
        "area": (64, 64),  # world have 64x64 elems, this is the grid
        "view": (9, 9),  # the player sees 9x9 elems from the grid. 9x9 is default
        # "view": (
        #     6,
        #     6,
        # ),  # * we can make it 6x6 to see 36 elems so we can caption all to 1 prompt,
        # and allow LLM to be better
        "size": (
            64,
            64,
        ),  # resolution of the image for the obs, if make it bigger: see the same view elems in better resolution.
        "reward": True,
        "length": 10000,
        "seed": None,
    }

    env = crafter_local.Env(**env_kwargs)  # Create the environment
    obs = env.reset()  # Start a new environment
    _, _, _, state_info = env.step(0)  # Take an action (example: action index 0)

    inventory, achievements, semantic, player_pos, reward = (
        state_info["inventory"],
        state_info["achievements"],
        state_info["semantic"],
        state_info["player_pos"],
        state_info["reward"],
    )

    obs_captioner = ObsCaptioner(env)
    state_description = obs_captioner.caption(state_info)
    print(state_description)
