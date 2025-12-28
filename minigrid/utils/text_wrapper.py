from copy import deepcopy

from gymnasium import spaces
from gymnasium.core import ActionWrapper, ObservationWrapper
from minigrid.core.actions import Actions
from minigrid.core.constants import IDX_TO_COLOR, IDX_TO_OBJECT, STATE_TO_IDX

IDX_TO_STATE = {v: k for k, v in STATE_TO_IDX.items()}


class MinigridTextObservationWrapperCoordinates(ObservationWrapper):
    @property
    def spec(self):
        return self.env.spec

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = deepcopy(self.env.observation_space)
        self.observation_space.spaces["text"] = spaces.Text(max_length=4096)
        self.text_observation = ""

    def observation(self, observation) -> dict:
        # Decode objects in the 'image' observation
        # Represent them as strings

        text_obs = ""
        image = observation["image"]
        h, w, _ = image.shape
        walls_coords = []
        for i in range(h):
            for j in range(w):
                cell = image[i, j]
                object_idx, color_idx, state_idx = cell
                object_type = IDX_TO_OBJECT[object_idx]
                color = IDX_TO_COLOR[color_idx]

                if object_type == "door":
                    state = IDX_TO_STATE[state_idx] + " "
                else:
                    state = ""

                if object_type == "unseen" or object_type == "empty":
                    continue
                elif object_type == "wall":
                    wall_color = color
                    walls_coords.append((i, j))
                else:
                    text_obs += f"{state}{color} {object_type} at {(i, j)}\n"
        if walls_coords:
            text_obs += f"{wall_color} walls at {walls_coords}\n"
        self.text_observation = text_obs
        return observation

    def get_text_observation(self):
        return self.text_observation


class MinigridTextObservationWrapperFull(ObservationWrapper):
    @property
    def spec(self):
        return self.env.spec

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = deepcopy(self.env.observation_space)
        self.observation_space.spaces["text"] = spaces.Text(max_length=4096)
        self.text_observation = ""

    def observation(self, observation) -> dict:
        # Decode objects in the 'image' observation
        # Represent them as strings

        text_obs = ""
        image = observation["image"]
        h, w, _ = image.shape
        # Determine the agent's position based on the observation window size
        agent_pos = (h // 2, w - 1)  # Default assumption for other sizes

        walls_coords = []
        items = []

        def get_relative_position(i, j):
            di, dj = i - agent_pos[0], j - agent_pos[1]
            distance = abs(di) + abs(dj)
            if object_type == "wall" and color == "grey":
                if di == 0:  # Directly in front of the agent
                    return f"{distance} tiles in front of"
                elif di < 0 and dj == 0:  # Same row as the agent
                    return f"{distance} tiles to the left"
                elif di > 0 and dj == 0:
                    return f"{distance} tiles to the right"
                return ""  # Exclude objects not directly left, right, or front
            elif object_type == "key" and di == 0 and dj == 0:
                return "carried by the agent"
            else:
                if dj < 0:  # In front of the agent
                    if di < 0:
                        return f"{distance} tiles in the front-left area"
                    elif di == 0:
                        return f"{distance} tiles in front of"
                    else:
                        return f"{distance} tiles in the front-right area"
                elif dj == 0:  # Same row as the agent
                    if di < 0:
                        return f"{distance} tiles to the left"
                    elif di > 0:
                        return f"{distance} tiles to the right"
            return ""

        for i in range(h):
            for j in range(w):
                cell = image[i, j]
                object_idx, color_idx, state_idx = cell
                object_type = IDX_TO_OBJECT[object_idx]
                color = IDX_TO_COLOR[color_idx]

                if object_type == "door":
                    state = IDX_TO_STATE[state_idx] + " "
                else:
                    state = ""

                if object_type == "unseen" or object_type == "empty":
                    continue
                elif object_type == "wall":
                    wall_color = color
                    position = get_relative_position(i, j)
                    if position:
                        walls_coords.append((wall_color, position))
                else:
                    position = get_relative_position(i, j)
                    if position:
                        items.append((state, color, object_type, position))

        # Aggregate descriptions
        item_descriptions = {}
        for state, color, object_type, position in items:
            description = f"{state}{color} {object_type} {position}"
            if description not in item_descriptions:
                item_descriptions[description] = 0
            item_descriptions[description] += 1

        for description, count in item_descriptions.items():
            if count == 1:
                text_obs += f"There is a {description}.\n"
            else:
                text_obs += f"There are {count} {description}s.\n"

        if walls_coords:
            wall_description = {}
            for color, position in walls_coords:
                if position not in wall_description:
                    wall_description[position] = []
                wall_description[position].append(color)

            for position, colors in wall_description.items():
                unique_colors = set(colors)
                for color in unique_colors:
                    count = colors.count(color)
                    if count == 1:
                        text_obs += f"There is a {color} wall {position}.\n"
                    else:
                        text_obs += f"There are {count} {color} walls {position}.\n"

        self.text_observation = text_obs
        return observation

    def get_text_observation(self):
        return self.text_observation


class MinigridTextObservationWrapperFull2(ObservationWrapper):
    @property
    def spec(self):
        return self.env.spec

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = deepcopy(self.env.observation_space)
        self.observation_space.spaces["text"] = spaces.Text(max_length=4096)
        self.text_observation = ""

    def observation(self, observation) -> dict:
        # Decode objects in the 'image' observation
        # Represent them as strings

        text_obs = ""
        image = observation["image"]
        h, w, _ = image.shape
        # Determine the agent's position based on the observation window size
        agent_pos = (h // 2, w - 1)  # Default assumption for other sizes

        walls_coords = []
        items = {}

        def get_relative_position(i, j):
            di, dj = i - agent_pos[0], j - agent_pos[1]
            distance = abs(di) + abs(dj)
            if dj < 0:  # In front of the agent
                if di < 0:
                    return f"{distance} tiles front-left"
                elif di == 0:
                    return f"{distance} tiles front"
                else:
                    return f"{distance} tiles front-right"
            elif dj == 0:  # Same row as the agent
                if di < 0:
                    return f"{distance} tiles left"
                elif di > 0:
                    return f"{distance} tiles right"
            return ""

        for i in range(h):
            for j in range(w):
                cell = image[i, j]
                object_idx, color_idx, state_idx = cell
                object_type = IDX_TO_OBJECT[object_idx]
                color = IDX_TO_COLOR[color_idx]

                if object_type == "door":
                    state = IDX_TO_STATE[state_idx] + " "
                else:
                    state = ""

                if object_type == "unseen" or object_type == "empty":
                    continue
                elif object_type == "wall":
                    wall_color = color
                    position = get_relative_position(i, j)
                    if position:
                        walls_coords.append(position)
                else:
                    position = get_relative_position(i, j)
                    if position:
                        item_key = f"{color} {object_type}"
                        if item_key not in items:
                            items[item_key] = []
                        items[item_key].append(position)

        # Aggregate wall descriptions
        if walls_coords:
            wall_description = {}
            for position in walls_coords:
                if position not in wall_description:
                    wall_description[position] = 0
                wall_description[position] += 1

            wall_descriptions = [
                f"{count} tiles {position}" if count > 1 else f"1 tile {position}"
                for position, count in wall_description.items()
            ]
            text_obs += "Grey walls: " + ", ".join(wall_descriptions) + "\n"

        # Aggregate other items descriptions
        for item_key, positions in items.items():
            position_descriptions = [f"{position}" for position in positions]
            text_obs += f"{item_key.capitalize()}: " + ", ".join(position_descriptions) + "\n"

        self.text_observation = text_obs.strip()
        return observation

    def get_text_observation(self):
        return self.text_observation
