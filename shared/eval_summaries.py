import csv
import os
import sys

import numpy as np
import openai
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from openai import OpenAI
from rouge import Rouge
from sklearn.metrics.pairwise import cosine_similarity

# from sentence_transformers import SentenceTransformer, util

# Load OpenAI API key from environment variable
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is required but not set")
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
client = OpenAI()


def compute_rouge_scores(generated_summary, reference_summary):
    rouge = Rouge()
    scores = rouge.get_scores(generated_summary, reference_summary, avg=True)
    return scores


def compute_bleu_score(generated_summary, reference_summary):
    reference_summary = reference_summary.split()
    generated_summary = generated_summary.split()

    # Use a smoothing function to handle cases with no higher-order n-gram overlaps
    smoothing_function = SmoothingFunction().method4
    score = sentence_bleu([reference_summary], generated_summary, smoothing_function=smoothing_function)

    return score


def compute_semantic_similarity(generated_summary, reference_summary):
    def get_embedding(text, model="text-embedding-3-large"):
        text = text.replace("\n", " ")
        return client.embeddings.create(input=[text], model=model).data[0].embedding

    gen_embedding = get_embedding(generated_summary)
    ref_embedding = get_embedding(reference_summary)

    # Convert embeddings to numpy arrays and reshape for cosine similarity
    gen_embedding = np.array(gen_embedding).reshape(1, -1)
    ref_embedding = np.array(ref_embedding).reshape(1, -1)

    similarity = cosine_similarity(gen_embedding, ref_embedding)[0][0]
    return similarity


def evaluate_summaries(generated_summaries, reference_summary):
    rouge_scores_list = []
    bleu_scores_list = []
    semantic_similarity_list = []

    for generated_summary in generated_summaries:
        rouge_scores = compute_rouge_scores(generated_summary, reference_summary)
        bleu_score = compute_bleu_score(generated_summary, reference_summary)
        semantic_similarity = compute_semantic_similarity(generated_summary, reference_summary)

        rouge_scores_list.append(rouge_scores["rouge-1"]["f"])
        bleu_scores_list.append(bleu_score)
        semantic_similarity_list.append(semantic_similarity)

    rouge_mean = np.mean(rouge_scores_list)
    rouge_std = np.std(rouge_scores_list)
    bleu_mean = np.mean(bleu_scores_list)
    bleu_std = np.std(bleu_scores_list)
    semantic_mean = np.mean(semantic_similarity_list)
    semantic_std = np.std(semantic_similarity_list)

    print(f"ROUGE Scores List: {rouge_scores_list}")
    print(f"BLEU Scores List: {bleu_scores_list}")
    print(f"Semantic Similarity List: {semantic_similarity_list}")

    print(
        {
            "ROUGE-1 F1 Score": {"mean": rouge_mean, "std": rouge_std},
            "BLEU Score": {"mean": bleu_mean, "std": bleu_std},
            "Semantic Similarity": {"mean": semantic_mean, "std": semantic_std},
        }
    )
    print("\n Best summary index: ", np.argmax(rouge_scores_list), " with ROUGE score: ", np.max(rouge_scores_list))
    print("\n Best summary index: ", np.argmax(bleu_scores_list), " with BLEU score: ", np.max(bleu_scores_list))
    print(
        "\n Best summary index: ",
        np.argmax(semantic_similarity_list),
        " with Semantic Similarity: ",
        np.max(semantic_similarity_list),
    )


def evaluate_two_summaries(summary1, summary2):
    rouge_scores = compute_rouge_scores(summary1, summary2)
    bleu_score = compute_bleu_score(summary1, summary2)
    semantic_similarity = compute_semantic_similarity(summary1, summary2)

    print(
        {
            "ROUGE-1 F1 Score": rouge_scores["rouge-1"]["f"],
            "BLEU Score": bleu_score,
            "Semantic Similarity": semantic_similarity,
        }
    )


# def bert_semantic_similarity(generated_summary, reference_summary):
#     try:
#         # Load the model
#         model = SentenceTransformer('all-MiniLM-L6-v2')
#         print("Model loaded successfully!")
#
#         # Compute embeddings
#         gen_embedding = model.encode(generated_summary)
#         ref_embedding = model.encode(reference_summary)
#
#         # Compute cosine similarity
#         similarity = util.cos_sim(gen_embedding, ref_embedding).item()
#         return similarity
#     except Exception as e:
#         print(f"Error: {e}")
#         return None

# Example usage


# generated_summary = "This is the generated summary."
# reference_summary = "This is the reference summary."
# similarity = compute_semantic_similarity(generated_summary, reference_summary)
# if similarity is not None:
#     print(f"Semantic similarity: {similarity}")
# else:
#     print("Failed to compute similarity.")


def run_evaluate_summary():
    reference_summary = """
        The agent walks straight until reaching a wall, then it turns right and continues in the same manner of going straight until a wall is met. This agent progresses this way along the environment borders clockwise. If it sees the key it will go to it, but it seems this only occurs when the key is at most 1 cell away from it, i.e. in a neighboring cell, otherwise it does not see it. 
        After finding a key it will continue in its direction moving straight again until hitting a wall.
        Here too there are some instances where the agent gets stuck for no apparent reason. 

        """

    baseline_reference_summary = """
        In the MiniGrid unlocked environment, the agent operates within a grid-based world, navigating through rooms and corridors. The primary objective of the agent is to locate and reach the green goal square, which signifies the completion of the task. The environment is devoid of obstacles, allowing the agent to move freely in four directions: up, down, left, and right.
        
        The agent employs reinforcement learning techniques to learn an optimal policy for reaching the goal efficiently. It explores the environment, gathering observations from its surroundings to make informed decisions. Each step is driven by the agent’s goal-oriented behavior, seeking the shortest and most efficient path to the goal square.
        
        As the agent interacts with the environment, it continuously updates its strategy based on the rewards received for reaching the goal. The learning process involves balancing exploration and exploitation to maximize the cumulative reward over time. The agent’s ability to navigate effectively and adapt to the environment’s layout highlights its potential in solving navigation tasks in grid-based settings.
        """

    baseline_reference_summary_2 = """
        The RL agent navigates through the environment to achieve its goals. It interacts with objects such as keys and doors to complete tasks. The agent shows basic decision-making by moving towards visible objects and avoiding obstacles. It follows a straightforward strategy, exploring its surroundings and responding to stimuli within its field of vision. Across different episodes, the agent consistently seeks out key items needed to progress, demonstrating a general but reliable approach to task completion.
        """

    evaluate_two_summaries(reference_summary, baseline_reference_summary_2)
    # print(bert_semantic_similarity(reference_summary, baseline_reference_summary_2))
    sys.exit()

    run_path = "wandb_models_logs/MiniGrid-ModGridUnlock-v0/run-12052024_151503-t057sw63-silver-mountain-7"
    experience_id = "experience-20240620_150910-ep_70-mode_optimal"
    generated_summaries_path = os.path.join(run_path, "experiences", experience_id, "experience_summaries.csv")

    generated_summaries = []
    with open(generated_summaries_path, "r") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            generated_summaries.append(f"{row['Summary']}\n\n")

    evaluate_summaries(generated_summaries, reference_summary)


if __name__ == "__main__":
    run_evaluate_summary()
