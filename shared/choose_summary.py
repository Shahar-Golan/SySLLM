import csv
import os
import sys
from collections import defaultdict
from typing import List

import matplotlib.pyplot as plt
import numpy as np
from openai import OpenAI
from sklearn.decomposition import PCA

# Load OpenAI API key from environment variable
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required but not set")
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
client = OpenAI()


def get_embedding(text: str, model: str = "text-embedding-3-small") -> List[float]:
    """
    Generate an embedding for the given text using the specified model.

    :param text: The input text to generate the embedding for.
    :param model: The model to use for generating the embedding.
    :return: A list of floats representing the embedding of the input text.
    """
    text = text.replace("\n", " ")
    return client.embeddings.create(input=[text], model=model).data[0].embedding


def run_embeddings(summaries) -> None:
    """
    Generate embeddings for the given summaries and visualize them using PCA.
    :param summaries: A list of text summaries for which embeddings will be generated.
    :return:
    """
    # Generate embeddings for each summary and store in a dictionary
    summaries_embeddings = {i: get_embedding(summary) for i, summary in enumerate(summaries)}

    # Ensure the embeddings are ordered by their indices
    ordered_embeddings = np.array([summaries_embeddings[i] for i in range(len(summaries))])

    # Calculate the centroid in the original semantic space
    centroid = np.mean(ordered_embeddings, axis=0)

    # Find the closest summary to the centroid in the original space
    distances = np.linalg.norm(ordered_embeddings - centroid, axis=1)
    sorted_summaries_indexes = np.argsort(distances)
    closest_summary_index = sorted_summaries_indexes[0]
    middle_summary_index = sorted_summaries_indexes[(len(distances) - 1) // 2]
    print(sorted_summaries_indexes)
    print(
        f"Closest summary to centroid index: {closest_summary_index}\n"
        f"Middle distance summary to centroid index: {middle_summary_index}\n"
        f"Chosen summary: {summaries[middle_summary_index]}\n\n"
    )

    # Define a color mapping for up to 6 summaries
    # color_mapping = {0: "blue", 1: "red", 2: "yellow", 3: "grey", 4: "green", 5: "purple"}
    # color_list = [color_mapping[i % len(color_mapping)] for i in range(len(summaries))]

    # Perform PCA
    pca = PCA(n_components=2)
    reduced_embeddings = pca.fit_transform(ordered_embeddings)

    # Project the centroid to the reduced space
    reduced_centroid = pca.transform([centroid])[0]

    # Create the plot
    fig, ax = plt.subplots()

    # Plot points
    # ax.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], label="Summaries")
    # Plot points and annotate with index numbers
    for i, point in enumerate(reduced_embeddings):
        ax.scatter(point[0], point[1], label=f"Summary {i + 1}")
        ax.text(point[0], point[1], f"{i + 1}", fontsize=9, ha="right")

    # Plot centroid
    ax.scatter(reduced_centroid[0], reduced_centroid[1], color="red", label="Centroid", marker="X")

    # Highlight the closest summary
    ax.scatter(
        reduced_embeddings[closest_summary_index, 0],
        reduced_embeddings[closest_summary_index, 1],
        color="green",
        label="Closest Summary",
        marker="o",
    )

    # Create custom legends
    # custom_legend = [plt.Line2D([0], [0], color=color, marker='o', linestyle='') for color in color_mapping.values()]
    # ax.legend(custom_legend, [f'Summary {num}' for num in color_mapping.keys()], title="Color to Summary Mapping")
    ax.legend()
    plt.title("PCA of Summaries")
    plt.show()


def run_choose_summary() -> None:
    """
    Run the choose_summary script to generate embeddings for the summaries in the specified path.
    :return:
    """
    # run_path = "wandb_models_logs/MiniGrid-ModGridUnlock-v0/run-12052024_151503-t057sw63-silver-mountain-7"
    # experience_id = "experience-20240620_150910-ep_70-mode_optimal"
    # generated_summaries_path = os.path.join(run_path, 'experiences', experience_id, 'experience_summaries_3.csv')
    # generated_summaries_path_list = ["final_summaries/experience_summaries_faithful_wildflower.csv",
    #                                  "final_summaries/experience_summaries_silver_mountain.csv",
    #                                  "final_summaries/experience_summaries_random.csv"]

    generated_summaries_path_list = [
        "wandb_models_logs/MiniGrid-SimpleCrossingS11N5-v0/run-20241201_083408-0mz1028h-valiant-fire-3/experiences/experience-20241201_203246-ep_50-mode_optimal/experience_summaries.csv"
    ]
    for generated_summaries_path in generated_summaries_path_list:
        generated_summaries = []
        with open(generated_summaries_path, "r") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                generated_summaries.append(f"{row['Summary']}\n\n")

        run_embeddings(generated_summaries)


if __name__ == "__main__":
    run_choose_summary()
