import gym


class RewardWrapper(gym.Wrapper):
    def __init__(self, env, reward_function=None):
        super().__init__(env)
        # if reward_function is None:
        #     raise ValueError("RewardWrapper requires a reward_function argument.")
        self.reward_function = reward_function  # Use an external function
        self.prev_info = None

    def step(self, action):
        obs, reward, done, info = self.env.step(action)

        # Initialize prev_info on the first step
        if self.prev_info is None:
            self.prev_info = info.copy()
            return obs, reward, done, info  # Skip reward function on first step

        # Apply reward function
        if self.reward_function is not None:
            reward = self.reward_function(info, reward, self.prev_info)

        # Update previous info for next step
        self.prev_info = info.copy()

        return obs, reward, done, info

    def __getattr__(self, name):
        """Forward attribute requests to the underlying environment."""
        return getattr(self.env, name)
