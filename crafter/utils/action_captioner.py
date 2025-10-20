class ActionCaptioner:
    """Maps action indices to action descriptions."""

    def __init__(self, action_map):
        """
        Initializes the ActionCaptioner with a given mapping of actions.

        :param action_map: Dictionary mapping action names to their respective details,
                               including index and requirement.
        """
        self.action_map = action_map

    def caption(self, action_index, action_token_desc=True):
        """
        Returns a formatted caption for a given action index.

        :param action_index: Integer index of the action.
        :param action_token_desc: If True, use alphabet letters for the action index.
        :return: Formatted action description string.
        """
        # action_tokens = self.get_actions_tokens_list()
        for action_name, action_info in self.action_map.items():
            if action_info["index"] == action_index:
                # prefix = f"Action index={action_index}: "
                # if action_token_desc:
                #     # letter = action_tokens[action_index]
                #     prefix = f"Action: "
                # TODO may add requirement to the caption
                # return f"{action_name}, Requirement: {action_info['requirement']}"
                return f"{action_name}"
        raise ValueError(f"Invalid action index: {action_index}")

    def num_actions(self):
        """
        Returns the number of actions in the mapping.

        :return: Integer number of actions.
        """
        return len(self.action_map)

    def caption_all(self, mask_indices=None):
        """
        Returns formatted descriptions for all actions.

        :return: String containing formatted descriptions of all actions.
        """
        if mask_indices is None:
            mask_indices = []
        output = []
        for idx in range(self.num_actions()):
            if idx in mask_indices:
                continue
            output.append(self.caption(idx))
        return "\n".join(output)

    # func to get actions in list, sorted by index:
    def get_actions_descriptions_list(self):
        return [self.caption(idx) for idx in range(self.num_actions())]

    def get_actions_tokens_list(self, mask_indices=None):
        tokens = [chr(ord("A") + idx) for idx in range(self.num_actions())]
        if mask_indices is not None:
            tokens = [
                token for idx, token in enumerate(tokens) if idx not in mask_indices
            ]
        return tokens

    def token_description(self):
        return "english uppercase letter"

    def get_action_index(self, action_str):
        """
        Retrieves the index of an action given its name.

        :param action_str: String name of the action.
        :return: Integer index of the action.
        """
        for action_name, action_info in self.action_map.items():
            if action_name == action_str:
                return action_info["index"]
        raise ValueError(f"Invalid action string: {action_str}")

    def get_action_name(self, action_index):
        for action_name, action_info in self.action_map.items():
            if action_info["index"] == action_index:
                return action_name
        raise ValueError(f"Invalid action index: {action_index}")
