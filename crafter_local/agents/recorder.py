from crafter import Recorder

# class MyRecorder(Recorder):
#     def __init__(self, env, directory, save_stats=True, save_video=False, save_episode=False, video_size=(512, 512), reward_function=None):
#         """
#         Initializes MyRecorder with an additional field while keeping Recorder's behavior.

#         :param env: The environment to wrap.
#         :param directory: Directory where recordings are saved.
#         :param save_stats: Whether to save statistics.
#         :param save_video: Whether to save videos.
#         :param save_episode: Whether to save episodes.
#         :param video_size: Size of the video recordings.
#         :param reward_function: Optional function to modify rewards.
#         """
#         # Store the original env before it gets wrapped by Recorder
#         self.original_env = env

#         # Store the reward function
#         self.reward_function = reward_function

#         # Keep track of previous info for reward calculation
#         self.prev_info = None

#         # Call the original Recorder's constructor
#         # This will wrap the environment with StatsRecorder, VideoRecorder, etc.
#         super().__init__(env, directory, save_stats, save_video, save_episode, video_size)

#         # Create a custom wrapper around the final wrapped environment
#         self._wrapped_env = self._env
#         self._env = _RewardFunctionWrapper(self._wrapped_env, self.reward_function)

#     def reset(self):
#         """Reset the environment and clear previous info."""
#         self.prev_info = None
#         return self._env.reset()


# class _RewardFunctionWrapper:
#     """
#     Internal wrapper class that applies a reward function to the environment.
#     """

#     def __init__(self, env, reward_function):
#         self._env = env
#         self.reward_function = reward_function
#         self.prev_info = None

#     def reset(self):
#         """Reset the environment and clear previous info."""
#         self.prev_info = None
#         return self._env.reset()

#     def step(self, action):
#         """Apply the reward function to the step result."""
#         obs, reward, done, info = self._env.step(action)

#         # Initialize prev_info on the first step
#         if self.prev_info is None:
#             self.prev_info = info.copy()
#             return obs, reward, done, info

#         # Apply reward function if provided
#         if self.reward_function is not None:
#             reward = self.reward_function(info, reward, self.prev_info)

#         # Update previous info for next step
#         self.prev_info = info.copy()

#         return obs, reward, done, info

#     def __getattr__(self, name):
#         """Delegate all other attribute access to the wrapped environment."""
#         if name.startswith("__"):
#             raise AttributeError(name)
#         return getattr(self._env, name)


class MyRecorder(Recorder):
    def __init__(
        self,
        env,
        directory,
        save_stats=True,
        save_video=False,
        save_episode=False,
        video_size=(512, 512),
        reward_function=None,
        max_steps=None,
    ):
        """
        Initializes MyRecorder with an additional field while keeping Recorder's behavior.

        :param env: The environment to wrap.
        :param directory: Directory where recordings are saved.
        :param save_stats: Whether to save statistics.
        :param save_video: Whether to save videos.
        :param save_episode: Whether to save episodes.
        :param video_size: Size of the video recordings.
        :param reward_function: Optional function to modify rewards.
        :param max_steps: Maximum number of steps allowed per episode (None means no limit).
        """
        # Store the original env before it gets wrapped by Recorder
        self.original_env = env

        # Store the reward function
        self.reward_function = reward_function

        # Store the max steps limit
        self.max_steps = max_steps

        # Keep track of previous info for reward calculation
        self.prev_info = None

        # Call the original Recorder's constructor
        # This will wrap the environment with StatsRecorder, VideoRecorder, etc.
        super().__init__(env, directory, save_stats, save_video, save_episode, video_size)

        # Create a custom wrapper around the final wrapped environment
        self._wrapped_env = self._env
        self._env = _RewardFunctionWrapper(self._wrapped_env, self.reward_function, self.max_steps)

    def reset(self):
        """Reset the environment and clear previous info."""
        self.prev_info = None
        return self._env.reset()


class _RewardFunctionWrapper:
    """
    Internal wrapper class that applies a reward function to the environment
    and limits the maximum number of steps per episode.
    """

    def __init__(self, env, reward_function, max_steps=None):
        self._env = env
        self.reward_function = reward_function
        self.prev_info = None
        self.max_steps = max_steps
        self._current_steps = 0

    def reset(self):
        """Reset the environment, clear previous info, and reset step counter."""
        self.prev_info = None
        self._current_steps = 0  # Reset step counter
        return self._env.reset()

    def step(self, action):
        """Apply the reward function to the step result and check step limit."""
        obs, reward, done, info = self._env.step(action)
        self._current_steps += 1  # Increment step counter

        # Check if max steps limit is reached
        if self.max_steps is not None and self._current_steps >= self.max_steps:
            done = True
            info["max_steps_reached"] = True

        # Initialize prev_info on the first step
        if self.prev_info is None:
            self.prev_info = info.copy()
            return obs, reward, done, info

        # Apply reward function if provided
        if self.reward_function is not None:
            reward = self.reward_function(info, reward, self.prev_info)

        # Update previous info for next step
        self.prev_info = info.copy()

        return obs, reward, done, info

    def __getattr__(self, name):
        """Delegate all other attribute access to the wrapped environment."""
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._env, name)
