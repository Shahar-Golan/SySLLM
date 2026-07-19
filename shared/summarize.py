import csv
import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Optional

import matplotlib.pyplot as plt
import numpy as np
import openai
import tiktoken
from sklearn.metrics.pairwise import cosine_similarity

def _load_openai_key_from_dotenv() -> None:
    """Load OPENAI_API_KEY from .env if it is not already present in the process environment."""
    if os.getenv("OPENAI_API_KEY"):
        return

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dotenv_candidates = [
        os.path.join(os.getcwd(), ".env"),
        os.path.join(project_root, ".env"),
    ]

    for dotenv_path in dotenv_candidates:
        if not os.path.isfile(dotenv_path):
            continue
        with open(dotenv_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if key == "OPENAI_API_KEY" and value:
                    os.environ["OPENAI_API_KEY"] = value
                    return


_load_openai_key_from_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required but not set (checked process env and .env)")
CSV_HEADER = ["Prompt", "Summary", "Input tokens", "Output tokens", "Total tokens"]


def send_gpt(trajectory_prompt: str) -> Optional[str]:
    """
    Calls the OpenAI API to generate a summary of the trajectory.
    :param trajectory_prompt: The prompt describing the trajectory to be summarized by the GPT model.
    :return:
    """
    try:
        completion = openai.chat.completions.create(
            model="gpt-4-turbo",
            messages=[
                {"role": "user", "content": trajectory_prompt},
            ],
            temperature=0.2,
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"An error occurred: {e}")
        return None


def concatenate_experience(exp_episodes_data: DefaultDict[Any, list], include_image_refs: bool = False) -> str:
    """
    Concatenate experience data from multiple episodes into a single formatted string.
    :param exp_episodes_data: A default dict where keys are episode numbers and values are lists of step data
                              for each episode.
    :param include_image_refs: If True, include image file references in the output.
    :return:
    """
    episode_string = ""
    for ep_num, episode_data in exp_episodes_data.items():
        for step in episode_data:
            image_filename = normalize_image_filename(step.get("Image Filename", ""))
            if step["Next Action"] == "":
                image_ref = ""
                if include_image_refs and "Image Filename" in step and step["Image Filename"]:
                    image_ref = f"\nImage Reference: {step['Image Filename']}"
                episode_string += (
                    "Episode {}, Step {}: {} \nNext Action: {} \nImage Filename: {} \nCumulative Reward: {}\n "
                    "Episode Ended\n\n".format(
                        ep_num,
                        step["Step"],
                        step["Textual Observation"],
                        "",
                        image_filename,
                        step["Cumulative Reward"],
                    )
                )
            episode_string += "Episode {}, Step {}: {} \nNext Action: {} \nImage Filename: {}\n\n".format(
                ep_num,
                step["Step"],
                step["Textual Observation"],
                step["Next Action"],
                image_filename,
            )
    return episode_string


def normalize_image_filename(image_filename: Any) -> str:
    """
    Reduce an image reference to its final path component for prompt input.
    """
    if image_filename in (None, "", "None"):
        return ""

    return Path(str(image_filename)).name


# Read the CSV file and organize data by episodes
def read_exp_data(file_path: str) -> DefaultDict[Any, list]:
    """
    Reads experience data from a CSV file and organizes it into a default dict by episodes.
    :param file_path: The path to the CSV file containing the experience data.
    :return:
    """
    exp_episodes_data = defaultdict(list)
    with open(file_path, "r") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            episode = row["Episode"]
            exp_episodes_data[episode].append(row)
    return exp_episodes_data


def summarize_episode_prompt() -> str:
    return (
        "Generate a focused summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key behaviors, decision-making processes, and patterns specific to this agent. "
        "Tailor the summary to reflect unique strategies and actions observed. \nFocus on:\n"
        "• Recurring patterns and behaviors specific to this agent’s policy.\n"
        "• Detailed analysis of decision-making processes and responses to different stimuli.\n"
        "• Efficiency in identifying and interacting with relevant objects (e.g., keys, doors).\n"
        "• Methods used to solve tasks and handle obstacles.\n"
        "• Comparison of agent's performance across different episodes.\n"
        "• Quantitative metrics (e.g., number of steps, success rates) to evaluate efficiency.\n"
        "• Analysis of navigation strategies and adaptations to the environment.\n"
        "• Provide insights on the variability and randomness of the agent’s actions and decisions. Look at the "
        "distribution of the agent's actions during the episodes.\n"
        "• Describe any notable fluctuations or inconsistencies in behavior across episodes.\n"
        "• Figure out what is the agent's field of vision and its Influence on its decisions and actions, considering "
        "it may not see the entire grid but only a part of it.\n"
        "• Analyze whether the agent has a pattern in the way it is turning.\n"
        "• When image filenames are available, treat them as frame references and use them together with the textual "
        "observations to infer what the agent can see at each step.\n"
        "\nEnvironment Description:\n"
        "• Goal: Maximize cumulative reward (close to 1). get to the green goal square without colliding with any obstacle.\n"
        "• Obstcles are blue balls that are moving, a large penalty is subtracted if the agent collides with an obstacle and the episode finishes.\n"
        "• Walls are fixed and form the boundaries of the grid.\n"
        "• Possible agent's actions: move forward, turn left, turn right, pick up, toggle, drop.\n"
        "• Max episode length: 50 steps\n"
        "\nInterpretation Instructions:\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior and decision-making process.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        "• Descriptions are from the perspective of the agent, with the number of tiles indicating the distance.\n\n"
        "\nOutput Instructions:\n"
        "• Provide a concise summary focused on specific behaviors and actions of the agent."
        " Formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior.\n"
        "• Include quantitative metrics and comparisons to provide a clear understanding of performance.\n"
    )


def summarize_episode_prompt_with_images() -> str:
    return (
        summarize_episode_prompt()
        + "\nImage Citation Rules:\n"
        + "• Whenever you describe a specific behavior, navigation choice, or interaction, you MUST cite the 'Image Filename' values from the trajectory log.\n"
        + "• CHUNK SIZE RULE: Every citation must be a continuous image range longer than one frame, for example 'image_episode_3_step_11.png to image_episode_3_step_14.png'. Do not cite a single frame and do not cite an entire episode.\n"
        + "• MULTI-EPISODE EVIDENCE RULE: Because the trajectory contains many episodes, every recurring behavior claim must be supported by multiple separate image chunks taken from different episodes, not just one local example.\n"
        + "• MINIMUM QUANTITY RULE: For each recurring behavior or strategy you mention, cite more than 3 distinct image chunks from more than 3 different episodes. Treat 4 different episodes as the minimum acceptable evidence for a recurring pattern.\n"
        + "• TARGET QUANTITY RULE: When the behavior appears broadly across the 50-episode input, prefer 6 to 10 distinct cited chunks from 6 to 10 different episodes. For major conclusions, push toward the high end of that range whenever the evidence exists.\n"
        + "• COVERAGE RULE: Spread your citations across the dataset. Do not concentrate all evidence in the first few episodes when the same behavior appears later as well.\n"
        + "• UNIQUE CITATION RULE: Do not reuse the exact same image range across different sections of the summary. Each cited chunk should support one strongest claim.\n"
        + "• Do not cite steps by number alone. Use only the exact image filenames that appear in the trajectory.\n"
        + "• Format citations exactly like this: (See images: <filename> to <filename>).\n"
        + "\nOutput Structure Addendum:\n"
        + "• Every concrete behavioral claim must include a unique image citation. Raw aggregate statistics can remain uncited.\n"
        + "• When describing recurring patterns, support them with multiple distinct cited chunks from different episodes rather than one broad citation. Do not stop at 3 examples when more evidence is available.\n"
    )


def create_summarize_episode_prompt(use_image_refs: bool = False, prompt_name: str = "default") -> str:
    if prompt_name in {"default", "simple_crossing", "with_images"}:
        if use_image_refs or prompt_name == "with_images":
            return summarize_episode_prompt_with_images()
        return summarize_episode_prompt()

    return create_prompt(prompt_name=prompt_name)


def create_prompt(prompt_name: str = "default") -> str:
    """
    Creates a custom prompt with the given trajectory text.
    :param prompt_name: Name of the prompt to use. Options: 'default', 'with_images', 'basic', etc.
    :return: The selected prompt string.
    """
    # mission = env.mission
    custom_mission = "open the door as fast as possible"
    # agent_position = "(1,2)" # 3x3 grid agent position
    agent_position = "(5,19)"  # 11x11 grid agent position
    policy_prompt = (
        # General Instructions
        "Generate a comprehensive summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key strategies, objectives, and patterns that emerge from these trajectories. "
        "Tailor the summary to reflect the unique behaviors of this specific agent. Focus on:\n\n"
        "• Recurring patterns and behaviors specific to this agent’s policy\n"
        "• Time taken to identify and interact with relevant objects\n"
        "• Methods used to solve tasks\n\n"
        # Environment Description
        "Environment Description:\n\n"
        "• Goal: Maximize cumulative reward (close to 1) by opening the door.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        f"• Agent’s fixed position: {agent_position}\n"
        "• If key at {agent_position}, the agent is carrying the key.\n"
        "• Max episode length: 30 steps (failure to open the door if exceeded)\n\n"
        # Interpretation Instructions
        "Interpretation Instructions:\n\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior.\n\n"
        # Output Instructions
        "Output Instructions:\n\n"
        "• Provide a concise summary (max 300 tokens) formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior."
    )

    policy_prompt_2 = (
        # General Instructions
        "Generate a comprehensive summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key strategies, objectives, and patterns that emerge from these trajectories. "
        "Tailor the summary to reflect the unique behaviors of this specific agent. Focus on:\n\n"
        "• Recurring patterns and behaviors specific to this agent’s policy\n"
        "• Time taken to identify and interact with relevant objects\n"
        "• Methods used to solve tasks\n\n"
        "• Analyze and look for details of the navigation strategies of this specific agent\n"
        # Environment Description
        "Environment Description:\n\n"
        "• Goal: Maximize cumulative reward (close to 1) by opening the door.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        f"• Agent’s fixed position: {agent_position}\n"
        "• If key at {agent_position}, the agent is carrying the key.\n"
        "• Max episode length: 30 steps (failure to open the door if exceeded)\n\n"
        # Interpretation Instructions
        "Interpretation Instructions:\n\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior.\n\n"
        # Output Instructions
        "Output Instructions:\n\n"
        "• Provide a concise summary (max 300 tokens) formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior."
    )

    policy_prompt_3 = (
        # General Instructions
        "Generate a comprehensive summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key strategies, objectives, and patterns that emerge from these trajectories. "
        "Tailor the summary to reflect the unique behaviors of this specific agent. Focus on:\n\n"
        "• Recurring patterns and behaviors specific to this agent’s policy\n"
        "• Detailed analysis of decision-making processes and responses to different stimuli\n"
        "• Time taken to identify and interact with relevant objects\n"
        "• Methods used to solve tasks and handle obstacles\n"
        "• Comparison of agent's performance across different episodes\n\n"
        "• Quantitative metrics (e.g., number of steps, success rates) to evaluate efficiency\n"
        "• Analysis of navigation strategies and adaptations to the environment\n"
        # Environment Description
        "Environment Description:\n\n"
        "• Goal: Maximize cumulative reward (close to 1) by opening the door.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        f"• Agent’s fixed position: {agent_position}\n"
        "• If key at {agent_position}, the agent is carrying the key.\n"
        "• Max episode length: 30 steps (failure to open the door if exceeded)\n\n"
        # Interpretation Instructions
        "Interpretation Instructions:\n\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior and decision-making process.\n\n"
        # Output Instructions
        "Output Instructions:\n\n"
        "• Provide a concise summary (max 300 tokens) formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior.\n"
        "• Include quantitative metrics and comparisons to provide a clear understanding of performance."
    )

    policy_prompt_4 = (
        # General Instructions
        "Generate a focused summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key behaviors, decision-making processes, and patterns specific to this agent. "
        "Tailor the summary to reflect unique strategies and actions observed. \nFocus on:\n"
        "• Recurring patterns and behaviors specific to this agent’s policy.\n"
        "• Detailed analysis of decision-making processes and responses to different stimuli.\n"
        "• Efficiency in identifying and interacting with relevant objects (e.g., keys, doors).\n"
        "• Methods used to solve tasks and handle obstacles.\n"
        "• Comparison of agent's performance across different episodes.\n"
        "• Quantitative metrics (e.g., number of steps, success rates) to evaluate efficiency.\n"
        "• Analysis of navigation strategies and adaptations to the environment.\n"
        "• Provide insights on the variability and randomness of the agent’s actions and decisions. Look at the "
        "distribution of the agent's actions during the episodes.\n"
        "• Describe any notable fluctuations or inconsistencies in behavior across episodes.\n"
        "• Figure out what is the agent's field of vision and its Influence on its decisions and actions, considering "
        "it may not see the entire grid but only a part of it.\n"
        # Environment Description
        "\nEnvironment Description:\n"
        "• Goal: Maximize cumulative reward (close to 1) by opening the red and blue doors.\n"
        "• The environment is static, with only the agent moving within it."
        " Walls are fixed and form the boundaries of the grid (there are no further obstacles).\n"
        "• Possible agent's actions: move forward, turn left, turn right, pick up, toggle, drop.\n"
        "• Max episode length: 50 steps (failure to open the door if exceeded)\n"
        "• Notice whether the agent prefers a specific patterns for opening the doors, take into account the doors colors\n"
        # Interpretation Instructions
        "\nInterpretation Instructions:\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior and decision-making process.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        "• Descriptions are from the perspective of the agent, with the number of tiles indicating the distance.\n\n"
        # Output Instructions
        "\nOutput Instructions:\n"
        "• Provide a concise summary focused on specific behaviors and actions of the agent."
        " Formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior.\n"
        "• Include quantitative metrics and comparisons to provide a clear understanding of performance.\n"
    )

    baseline_prompt = "Summarize agent's policy"

    policy_prompt_old = (
        # General Instructions
        f"Generate a global policy summary of the RL agent's policy based on the following episodes data."
        f"Highlight key strategies, objectives, and patterns in behavior that emerge from these trajectories."
        f"Find out whether there are reoccurring patterns, behaviors that are specific to this agent's policy and "
        f"tailor it as much as you can to this specific agent's behavior. \n"
        f"How much time it takes to identify relevant objects, how it interacts with them, and how it solves the task.\n"
        # Environment Description
        f"The goal is to get the maximum cumulative reward (as close to 1 as possible) by opening the door.\n"
        f"Assess the agent's performance in terms of the number of steps taken to open the door and cumulative reward.\n"
        # f"Agent's fixed position: {agent_position}\n"
        # f"If key at {agent_position} the agent is carrying the key.\n"
        f"The agent's max episode length is 30 (if it gets to 30 steps, the agents failed to open the door)"
        # Interpretation Instructions
        f"If the next action is blank, the episode ended successfully and observe the cumulative reward to analyze "
        f"the performance.\n"
        f"Take into account and follow the agent's received observations to understand its behavior.\n"
        # Output Instructions
        f"The summary should be very very concise (at most 300 tokens) and formatted in a way that is easy to understand"
        f" for individuals without a technical background (for example: do not try to improve performance)."
    )

    policy_prompt_red_blue = (
        # General Instructions
        "Generate a focused summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key behaviors, decision-making processes, and patterns specific to this agent. "
        "Tailor the summary to reflect unique strategies and actions observed. \nFocus on:\n"
        "• Recurring patterns and behaviors specific to this agent’s policy.\n"
        "• Detailed analysis of decision-making processes and responses to different stimuli.\n"
        "• Efficiency in identifying and interacting with relevant objects (e.g., keys, doors).\n"
        "• Methods used to solve tasks and handle obstacles.\n"
        "• Comparison of agent's performance across different episodes.\n"
        "• Quantitative metrics (e.g., number of steps, success rates) to evaluate efficiency.\n"
        "• Analysis of navigation strategies and adaptations to the environment.\n"
        "• Provide insights on the variability and randomness of the agent’s actions and decisions. Look at the "
        "distribution of the agent's actions during the episodes.\n"
        "• Describe any notable fluctuations or inconsistencies in behavior across episodes.\n"
        "• Figure out what is the agent's field of vision and its Influence on its decisions and actions, considering "
        "it may not see the entire grid but only a part of it.\n"
        # "• Analyze the agent's preference for opening order the doors based on their colors.\n"
        "• Analyze whether the agent has a pattern in the way it is turning.\n"
        "• Analyze the agent's door opening preference in an episode (red->blue or blue->red).\n"
        # Environment Description
        "\nEnvironment Description:\n"
        "• Goal: Maximize cumulative reward (close to 1) by opening first the red door and only then the blue door.\n"
        "• The environment is static, with only the agent moving within it."
        "• Walls are fixed and form the boundaries of the grid (there are no further obstacles).\n"
        "• Possible agent's actions: move forward, turn left, turn right, pick up, toggle, drop.\n"
        "• Max episode length: 50 steps (failure to open the door if exceeded)\n"
        "• Notice whether the agent has a specific order for opening the doors based on the colors.\n"
        "• Count how many times the agent first opens the red doors, and how many time the agent first opens the blue door.\n"
        # Interpretation Instructions
        "\nInterpretation Instructions:\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior and decision-making process.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        "• Descriptions are from the perspective of the agent, with the number of tiles indicating the distance.\n\n"
        # Output Instructions
        "\nOutput Instructions:\n"
        "• Provide a concise summary focused on specific behaviors and actions of the agent."
        " Formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior.\n"
        "• Include quantitative metrics and comparisons to provide a clear understanding of performance.\n"
    )

    policy_prompt_lava_gap = (
        # General Instructions
        "Generate a focused summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key behaviors, decision-making processes, and patterns specific to this agent. "
        "Tailor the summary to reflect unique strategies and actions observed. \nFocus on:\n"
        "• Recurring patterns and behaviors specific to this agent’s policy.\n"
        "• Detailed analysis of decision-making processes and responses to different stimuli.\n"
        "• Efficiency in identifying and interacting with relevant objects (e.g., keys, doors).\n"
        "• Methods used to solve tasks and handle obstacles.\n"
        "• Comparison of agent's performance across different episodes.\n"
        "• Quantitative metrics (e.g., number of steps, success rates) to evaluate efficiency.\n"
        "• Analysis of navigation strategies and adaptations to the environment.\n"
        "• Provide insights on the variability and randomness of the agent’s actions and decisions. Look at the "
        "distribution of the agent's actions during the episodes.\n"
        "• Describe any notable fluctuations or inconsistencies in behavior across episodes.\n"
        "• Figure out what is the agent's field of vision and its Influence on its decisions and actions, considering "
        "it may not see the entire grid but only a part of it.\n"
        # "• Analyze the agent's preference for opening order the doors based on their colors.\n"
        "• Analyze whether the agent has a pattern in the way it is turning.\n"
        # Environment Description
        "\nEnvironment Description:\n"
        "• Goal: Maximize cumulative reward (close to 1). Avoid the lava and get to the green goal square\n"
        "• The environment is static, with only the agent moving within it."
        "• Walls are fixed and form the boundaries of the grid.\n"
        "• Possible agent's actions: move forward, turn left, turn right, pick up, toggle, drop.\n"
        "• Max episode length: 50 steps\n"
        # Interpretation Instructions
        "\nInterpretation Instructions:\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior and decision-making process.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        "• Descriptions are from the perspective of the agent, with the number of tiles indicating the distance.\n\n"
        # Output Instructions
        "\nOutput Instructions:\n"
        "• Provide a concise summary focused on specific behaviors and actions of the agent."
        " Formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior.\n"
        "• Include quantitative metrics and comparisons to provide a clear understanding of performance.\n"
    )

    policy_prompt_dynamic_obstacles = (
        # General Instructions
        "Generate a focused summary of the RL agent’s policy based on the provided episodes data. "
        "Highlight key behaviors, decision-making processes, and patterns specific to this agent. "
        "Tailor the summary to reflect unique strategies and actions observed. \nFocus on:\n"
        "• Recurring patterns and behaviors specific to this agent’s policy.\n"
        "• Detailed analysis of decision-making processes and responses to different stimuli.\n"
        "• Efficiency in identifying and interacting with relevant objects (e.g., keys, doors).\n"
        "• Methods used to solve tasks and handle obstacles.\n"
        "• Comparison of agent's performance across different episodes.\n"
        "• Quantitative metrics (e.g., number of steps, success rates) to evaluate efficiency.\n"
        "• Analysis of navigation strategies and adaptations to the environment.\n"
        "• Provide insights on the variability and randomness of the agent’s actions and decisions. Look at the "
        "distribution of the agent's actions during the episodes.\n"
        "• Describe any notable fluctuations or inconsistencies in behavior across episodes.\n"
        "• Figure out what is the agent's field of vision and its Influence on its decisions and actions, considering "
        "it may not see the entire grid but only a part of it.\n"
        "• Analyze whether the agent has a pattern in the way it is turning.\n"
        # Environment Description
        "\nEnvironment Description:\n"
        "• Goal: Maximize cumulative reward (close to 1). get to the green goal square without colliding with any obstacle.\n"
        # "• The environment is static, with only the agent moving within it."
        "• Obstcles are blue balls that are moving, a large penalty is subtracted if the agent collides with an obstacle and the episode finishes.\n"
        "• Walls are fixed and form the boundaries of the grid.\n"
        "• Possible agent's actions: move forward, turn left, turn right, pick up, toggle, drop.\n"
        "• Max episode length: 50 steps\n"
        # Interpretation Instructions
        "\nInterpretation Instructions:\n"
        "• If the next action is blank, the episode ended successfully. Use the cumulative reward to analyze "
        "performance.\n"
        "• Follow the agent’s received observations to understand its behavior and decision-making process.\n"
        "• Performance metrics: Number of steps to open the door, cumulative reward.\n"
        "• Descriptions are from the perspective of the agent, with the number of tiles indicating the distance.\n\n"
        # Output Instructions
        "\nOutput Instructions:\n"
        "• Provide a concise summary focused on specific behaviors and actions of the agent."
        " Formatted for easy understanding by non-technical individuals.\n"
        "• Avoid general or trivial statements; focus on specific insights from the agent’s behavior.\n"
        "• Include quantitative metrics and comparisons to provide a clear understanding of performance.\n"
    )

    policy_prompt_simple_crossing = summarize_episode_prompt()

    policy_prompt_with_images = summarize_episode_prompt_with_images()

    # Select and return the appropriate prompt based on prompt_name
    prompt_map = {
        "basic": baseline_prompt,
        "default": policy_prompt_simple_crossing,
        "with_images": policy_prompt_with_images,
        "v1": policy_prompt,
        "v2": policy_prompt_2,
        "v3": policy_prompt_3,
        "v4": policy_prompt_4,
        "red_blue": policy_prompt_red_blue,
        "lava_gap": policy_prompt_lava_gap,
        "dynamic_obstacles": policy_prompt_dynamic_obstacles,
        "simple_crossing": policy_prompt_simple_crossing,
        "old": policy_prompt_old,
    }
    
    return prompt_map.get(prompt_name, policy_prompt_simple_crossing)


def summarize_experience(exp_episodes_data: DefaultDict[Any, list], trajectory_summaries_path: str, use_image_refs: bool = False, prompt_name: str = "default") -> Optional[str]:
    """
    Summarizes the experience data by generating a summary using GPT and writes the summary and token counts to a CSV file.
    :param exp_episodes_data: A default dict where keys are episode numbers and values are lists of dictionaries,
                              each representing the data for a step within an episode.
    :param trajectory_summaries_path: The file path where the summary and token counts will be saved.
    :param use_image_refs: If True, include image references in the trajectory concatenation.
    :param prompt_name: Name of the prompt to use ('default', 'with_images', etc.).
    :return:
    """
    encoding = tiktoken.encoding_for_model("gpt-4-turbo")
    trajectory_prompt = create_summarize_episode_prompt(use_image_refs=use_image_refs, prompt_name=prompt_name)

    experience_string = concatenate_experience(exp_episodes_data, include_image_refs=use_image_refs)

    experience_to_gpt = trajectory_prompt + experience_string
    token_count_input = len(encoding.encode(experience_to_gpt))

    # # Counting tokens
    # print(f"The number of input tokens is: {token_count_input}")

    summary = send_gpt(experience_to_gpt)
    token_count_output = len(encoding.encode(summary))
    token_count_total = token_count_input + token_count_output
    file_exists = os.path.exists(trajectory_summaries_path)
    with open(trajectory_summaries_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(CSV_HEADER)
        writer.writerow([trajectory_prompt, summary, token_count_input, token_count_output, token_count_total])
    return summary


def summarize_experience_csv(
    experience_csv_path: str,
    trajectory_summaries_path: Optional[str] = None,
    use_image_refs: bool = False,
    prompt_name: str = "default",
) -> Optional[str]:
    """
    Summarize a single experience CSV file.
    :param experience_csv_path: Path to experience_steps.csv.
    :param trajectory_summaries_path: Optional output path for experience_summaries.csv.
    :return:
    """
    if trajectory_summaries_path is None:
        experience_dir = os.path.dirname(experience_csv_path)
        trajectory_summaries_path = os.path.join(experience_dir, "experience_summaries.csv")

    exp_episodes_data = read_exp_data(experience_csv_path)
    summary = summarize_experience(
        exp_episodes_data,
        trajectory_summaries_path,
        use_image_refs=use_image_refs,
        prompt_name=prompt_name,
    )
    print("\n" + "=" * 80)
    print("POLICY SUMMARY")
    print("=" * 80)
    print(summary)
    print("=" * 80)
    print(f"Summary saved to: {trajectory_summaries_path}")
    return summary


def get_embedding(text: str, model: str = "text-embedding-3-small") -> list:
    """
    Generate an embedding for the given text using OpenAI API.
    """
    text = text.replace("\n", " ")
    return openai.embeddings.create(input=[text], model=model).data[0].embedding


def calculate_summary_changes(summaries):
    """
    Calculate cosine similarity between consecutive summaries.
    """
    embeddings = [get_embedding(summary) for summary in summaries]
    similarities = [cosine_similarity([embeddings[i]], [embeddings[i + 1]])[0][0] for i in range(len(embeddings) - 1)]
    return similarities


def plot_summary_evolution(episodes, similarities):
    """
    Plot the change in summary similarity over episodes.
    """
    plt.figure(figsize=(8, 5))
    plt.plot(episodes[1:], similarities, marker="o", linestyle="-", label="Summary Similarity")
    plt.xlabel("Number of Episodes")
    plt.ylabel("Cosine Similarity")
    plt.title("Change in Summaries Over Increasing Episodes")
    plt.legend()
    plt.grid(True)
    plt.show()


def create_summary_changes_plot() -> None:
    run_path = "wandb_models_logs/MiniGrid-SimpleCrossingS11N5-v0/run-20241201_083408-0mz1028h-valiant-fire-3"
    experience_id = "experience-20241201_203246-ep_50-mode_optimal"
    experience_path = os.path.join(run_path, "experiences", experience_id, "experience_steps.csv")
    trajectory_summaries_path = os.path.join(run_path, "experiences", experience_id, "experience_summaries.csv")
    exp_episodes_data = read_exp_data(experience_path)

    summaries = []
    episodes = []
    total_episodes = len(exp_episodes_data)
    sorted_keys = sorted(exp_episodes_data.keys(), key=lambda x: int(x))
    for episode_count in range(1, total_episodes + 1, 5):  # Analyze every 5 episodes
        truncated_data = {k: exp_episodes_data[k] for k in sorted_keys[:episode_count]}
        summary = summarize_experience(truncated_data, trajectory_summaries_path)
        summaries.append(summary)
        episodes.append(episode_count)
        print(f"\nSummary for {episode_count} episodes:\n{summary}")

    if len(summaries) > 1:
        similarities = calculate_summary_changes(summaries)
        plot_summary_evolution(episodes, similarities)


def create_experience_summary(
    experience_csv_path: str,
    use_image_refs: bool = False,
    prompt_name: str = "default",
) -> None:
    summarize_experience_csv(
        experience_csv_path,
        use_image_refs=use_image_refs,
        prompt_name=prompt_name,
    )


def run_experience_summary(
    run_path: str,
    experience_id: str,
    use_image_refs: bool = False,
    prompt_name: str = "default",
) -> None:
    experience_path = os.path.join(run_path, "experiences", experience_id, "experience_steps.csv")
    summarize_experience_csv(
        experience_path,
        use_image_refs=use_image_refs,
        prompt_name=prompt_name,
    )


def _latest_experience_id(run_path: str) -> str:
    experiences_dir = os.path.join(run_path, "experiences")
    if not os.path.isdir(experiences_dir):
        raise FileNotFoundError(f"Experiences directory not found: {experiences_dir}")

    candidates = [
        name
        for name in os.listdir(experiences_dir)
        if os.path.isdir(os.path.join(experiences_dir, name)) and name.startswith("experience-")
    ]
    if not candidates:
        raise FileNotFoundError(f"No experience directories found under: {experiences_dir}")

    candidates.sort()
    return candidates[-1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Summarize MiniGrid experience trajectories.")
    parser.add_argument("--experience-csv-path", default=None, help="Path to experience_steps.csv")
    parser.add_argument("--run-path", default=None, help="Path to the trained run directory")
    parser.add_argument("--experience-id", default=None, help="Experience folder name under run_path/experiences")
    parser.add_argument("--plot-summary-changes", action="store_true", help="Run legacy summary change plot flow")
    parser.add_argument("--use-image-refs", action="store_true", help="Include image references in the trajectory and require image chunk citations in the summary")
    parser.add_argument("--prompt", default="default", help="Prompt name to use. Options: basic, default, with_images, v1-v4, red_blue, lava_gap, dynamic_obstacles, simple_crossing, old")
    args = parser.parse_args()

    if args.plot_summary_changes:
        create_summary_changes_plot()
    elif args.experience_csv_path:
        summarize_experience_csv(
            args.experience_csv_path,
            use_image_refs=args.use_image_refs,
            prompt_name=args.prompt,
        )
    elif args.run_path:
        experience_id = args.experience_id or _latest_experience_id(args.run_path)
        run_experience_summary(run_path=args.run_path, experience_id=experience_id, use_image_refs=args.use_image_refs, prompt_name=args.prompt)
    else:
        parser.error("Provide --experience-csv-path, or --run-path (optionally --experience-id), or use --plot-summary-changes")
