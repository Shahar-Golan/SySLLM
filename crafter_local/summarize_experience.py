"""
Crafter Experience Summarization

Generate LLM-based summaries of Crafter agent experiences using GPT.

Environment Required: sysllm_crafter
    conda activate sysllm_crafter
    python -m crafter.summarize_experience

Dependencies:
    - openai
    - tiktoken
    - python-dotenv (optional)
"""

import csv
import os
import argparse
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Optional

import openai
import tiktoken

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None

from crafter_local.utils import description as crafter_description
from crafter_local.utils.prompts import (
    summarize_episode_prompt,
    summarize_summaries_prompt,
    summarize_episode_prompt_with_images,
    summarize_summaries_prompt_with_images,
)

if load_dotenv is not None:
    # Load environment variables from project .env when available.
    load_dotenv()

# Access the API key
api_key = os.getenv("OPENAI_API_KEY")
CSV_HEADER = [
    "episode_num",
    "prompt",
    "summary",
    "num_input_tokens",
    "num_output_tokens",
    "total_tokens",
]


def send_gpt(trajectory_prompt: str) -> Optional[str]:
    """
    Calls the OpenAI API to generate a summary of the trajectory.
    :param trajectory_prompt: The prompt describing the trajectory to be summarized by the GPT model.
    :return:
    """
    try:
        client = openai.OpenAI()
        completion = client.chat.completions.create(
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
            cumulative_reward = step.get("cumulative_reward", step.get("cummulative_reward", ""))
            
            image_ref = ""
            if include_image_refs:
                # Extract just the filename from the full path (Crafter uses "image_path")
                if "image_path" in step and step["image_path"]:
                    image_filename = os.path.basename(step["image_path"])
                    image_ref = f"\nImage Reference: {image_filename}"
            
            episode_string += (
                "Episode {}, Step {}: {} \nNext Action: {} \nStep Reward {}, Cumulative Reward: {}{}\n "
                "Episode Ended\n\n".format(
                    step["episode"],
                    step["step"],
                    step["obs_text"],
                    step["act_text"],
                    step["reward"],
                    cumulative_reward,
                    image_ref,
                )
            )
    return episode_string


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
            episode = row["episode"]
            exp_episodes_data[episode].append(row)
    return exp_episodes_data


def create_summarize_episode_prompt(use_image_refs: bool = False) -> str:
    """
    Creates a custom prompt with the given trajectory text.
    :param use_image_refs: If True, use the prompt variant with image citation rules.
    """
    if use_image_refs:
        baseline_prompt = summarize_episode_prompt_with_images()
    else:
        baseline_prompt = summarize_episode_prompt()
    return baseline_prompt


def create_summary_of_summaries_prompt(use_image_refs: bool = False) -> str:
    """
    Creates a custom prompt with the given trajectory text.
    :param use_image_refs: If True, use the prompt variant with image citation aggregation rules.
    """
    if use_image_refs:
        baseline_prompt = summarize_summaries_prompt_with_images()
    else:
        baseline_prompt = summarize_summaries_prompt()
    return baseline_prompt


def summarize_experience(exp_episodes_data: DefaultDict[Any, list], trajectory_summaries_path: str, use_image_refs: bool = False) -> Optional[str]:
    """
    Summarizes each episode separately and then generates a final summary of all episode summaries.
    :param exp_episodes_data: A default dict where keys are episode numbers and values are lists of dictionaries,
                              each representing the data for a step within an episode.
    :param trajectory_summaries_path: The file path where the summary and token counts will be saved.
    :param use_image_refs: If True, include image references in the trajectory concatenation.
    :return:
    """
    encoding = tiktoken.encoding_for_model("gpt-4-turbo")

    crafter_info_prompt: str = crafter_description.crafter_world_info
    grid_info_prompt: str = crafter_description.grid_explanation

    episode_sum_prompt: str = create_summarize_episode_prompt(use_image_refs=use_image_refs)
    print(episode_sum_prompt)

    episode_summaries = []

    # Summarize each episode separately
    for episode, steps in exp_episodes_data.items():
        experience_string: str = concatenate_experience({episode: steps}, include_image_refs=use_image_refs)
        experience_to_gpt: str = crafter_info_prompt + grid_info_prompt + episode_sum_prompt + experience_string
        token_count_input = len(encoding.encode(experience_to_gpt))

        print(f"Summarizing episode {episode}, input tokens: {token_count_input}")
        summary: str = send_gpt(experience_to_gpt)

        if summary:
            episode_summaries.append(summary)

        print(f"Episode {episode} Summary:\n{summary}")

        token_count_output = len(encoding.encode(summary)) if summary else 0
        token_count_total = token_count_input + token_count_output
        file_exists = os.path.exists(trajectory_summaries_path)

        with open(trajectory_summaries_path, mode="a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if not file_exists:
                writer.writerow(CSV_HEADER)
            writer.writerow(
                [
                    episode,
                    episode_sum_prompt,
                    summary,
                    token_count_input,
                    token_count_output,
                    token_count_total,
                ]
            )

    # Final summary of all episode summaries
    if not episode_summaries:
        print("No episode summaries were generated. Check OPENAI_API_KEY and try again.")
        return None

    combined_summary_input = "\n\n".join(
        [f"Episode {idx+1} Summary:\n{summary}" for idx, summary in enumerate(episode_summaries)]
    )
    sum_sums_prompt = create_summary_of_summaries_prompt(use_image_refs=use_image_refs)
    sum_sums_to_gpt = crafter_info_prompt + sum_sums_prompt + combined_summary_input
    token_count_input = len(encoding.encode(sum_sums_to_gpt))
    final_summary = send_gpt(sum_sums_to_gpt)
    token_count_output = len(encoding.encode(final_summary)) if final_summary else 0
    token_count_total = token_count_input + token_count_output

    # Write the final summary to the CSV file
    file_exists = os.path.exists(trajectory_summaries_path)
    with open(trajectory_summaries_path, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(CSV_HEADER)
        writer.writerow(
            [
                "final_summary",
                sum_sums_prompt,
                final_summary,
                token_count_input,
                token_count_output,
                token_count_total,
            ]
        )

    return final_summary


def create_experience_summary() -> None:
    parser = argparse.ArgumentParser(description="Summarize Crafter experience trajectories")
    parser.add_argument(
        "--exp-dir",
        type=str,
        default=None,
        help="Path to an experience directory containing experience_steps.csv",
    )
    parser.add_argument(
        "--use-image-refs",
        action="store_true",
        help="Include image references in trajectory concatenation",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="default",
        help="Prompt name to use (currently not implemented for Crafter - reserved for future use)",
    )
    args = parser.parse_args()

    if args.exp_dir:
        exp_path_dir = Path(args.exp_dir)
    else:
        default_root = Path("experience_dir/DEFAULT")
        candidates = sorted([p for p in default_root.glob("exp_*") if p.is_dir()])
        if not candidates:
            raise FileNotFoundError(
                "No experience directories found under experience_dir/DEFAULT. "
                "Run 'python -m crafter_local.record' first or pass --exp-dir."
            )
        exp_path_dir = candidates[-1]

    exp_path = exp_path_dir / "experience_steps.csv"
    summaries_path = exp_path_dir / "experience_summaries.csv"
    if not exp_path.exists():
        raise FileNotFoundError(f"Experience CSV not found: {exp_path}")

    exp_episodes_data = read_exp_data(exp_path)
    summary = summarize_experience(exp_episodes_data, summaries_path, use_image_refs=args.use_image_refs)
    print(f"\nExperience Summary:\n{summary}")
    if args.use_image_refs:
        print(f"Using image references: True")


if __name__ == "__main__":
    create_experience_summary()
