from pathlib import Path

script = r'''#!/usr/bin/env python3
# Keep triple DOUBLE quotes here because the outer wrapper uses triple SINGLE quotes.
"""
trajectory_event_graph.py

Offline pipeline for a step-level MiniGrid CSV:

1. Validate the CSV and numerical formulas.
2. Split every episode into consecutive windows of at least two steps.
3. Iteratively merge similar adjacent windows inside each episode.
4. Represent every final window with numerical and action features.
5. Perform hierarchical clustering across all episodes.
6. Build a sparse similarity graph and report connected components.
7. Save extensive debug outputs for inspection.

Install:
    pip install pandas numpy scipy scikit-learn networkx

Example:
    python trajectory_event_graph.py ^
        --csv "experience_steps.csv" ^
        --output-dir "event_graph_output" ^
        --min-window-size 2 ^
        --within-threshold 2.0 ^
        --global-threshold 3.0 ^
        --neighbors 3 ^
        --verbose

Notes:
- Thresholds operate on standardized feature vectors.
- Lower thresholds produce more, smaller windows/clusters.
- Terminal critic drops are excluded from ordinary progress statistics.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger("trajectory_event_graph")


COLUMN_ALIASES = {
    "episode": ["Episode", "episode", "episode_id"],
    "step": ["Step", "step", "step_id"],
    "text": [
        "Textual Observation",
        "textual_observation",
        "caption",
        "observation_text",
    ],
    "action": ["Next Action", "next_action", "action"],
    "image": ["Image Filename", "image_filename", "image"],
    "step_reward": ["Step Reward", "step_reward", "reward"],
    "cumulative_reward": ["Cumulative Reward", "cumulative_reward"],
    "critic_before": [
        "Critic Value Before",
        "critic_value_before",
        "critic_before",
    ],
    "critic_after": [
        "Critic Value After",
        "critic_value_after",
        "critic_after",
    ],
    "value_change": ["Value Change", "value_change"],
    "td_error": ["TD Error", "td_error"],
    "discounted_return": [
        "Discounted Return",
        "discounted_return",
        "observed_discounted_return",
    ],
    "terminated": ["Terminated", "terminated", "done"],
    "truncated": ["Truncated", "truncated"],
}


REQUIRED_COLUMNS = [
    "episode",
    "step",
    "step_reward",
    "cumulative_reward",
    "critic_before",
    "critic_after",
    "value_change",
    "td_error",
    "discounted_return",
]


@dataclass
class Window:
    # A consecutive set of rows belonging to one episode

    window_id: str
    episode: int
    row_indices: list[int]

    @property
    def length(self) -> int:
        return len(self.row_indices)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Segment RL trajectories into windows, hierarchically cluster "
            "similar events, and build connected components."
        )
    )
    parser.add_argument("--csv", required=True, help="Path to the input CSV.")
    parser.add_argument(
        "--output-dir",
        default="event_graph_output",
        help="Directory for all generated outputs.",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
        help="Discount factor used for CSV formula validation.",
    )
    parser.add_argument(
        "--min-window-size",
        type=int,
        default=2,
        help="Initial minimum number of consecutive steps per window.",
    )
    parser.add_argument(
        "--within-threshold",
        type=float,
        default=2.0,
        help=(
            "Maximum standardized distance for merging adjacent windows "
            "inside one episode."
        ),
    )
    parser.add_argument(
        "--global-threshold",
        type=float,
        default=3.0,
        help=(
            "Distance threshold used to cut the global hierarchical "
            "clustering dendrogram."
        ),
    )
    parser.add_argument(
        "--neighbors",
        type=int,
        default=3,
        help="Maximum graph neighbors per window inside its global cluster.",
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=None,
        help=(
            "Maximum standardized distance for graph edges. "
            "Defaults to --global-threshold."
        ),
    )
    parser.add_argument(
        "--min-component-size",
        type=int,
        default=2,
        help="Minimum component size reported as a recurring event.",
    )
    parser.add_argument(
        "--no-action-features",
        action="store_true",
        help="Exclude action-frequency features from clustering.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed diagnostics to the terminal.",
    )
    return parser.parse_args()


def configure_logging(output_dir: Path, verbose: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.handlers.clear()
    LOGGER.setLevel(logging.DEBUG)

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream = logging.StreamHandler(sys.stdout)
    stream.setLevel(logging.DEBUG if verbose else logging.INFO)
    stream.setFormatter(formatter)
    LOGGER.addHandler(stream)

    file_handler = logging.FileHandler(
        output_dir / "debug.log", mode="w", encoding="utf-8"
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)


def resolve_columns(df: pd.DataFrame) -> dict[str, str | None]:
    resolved: dict[str, str | None] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        resolved[canonical] = next(
            (candidate for candidate in aliases if candidate in df.columns),
            None,
        )

    missing = [name for name in REQUIRED_COLUMNS if resolved[name] is None]
    if missing:
        accepted = {name: COLUMN_ALIASES[name] for name in missing}
        raise ValueError(
            "Missing required columns.\n"
            f"Accepted names for missing columns:\n{json.dumps(accepted, indent=2)}\n"
            f"Actual CSV columns:\n{list(df.columns)}"
        )

    return resolved


def canonicalize_dataframe(
    raw: pd.DataFrame,
    mapping: dict[str, str | None],
) -> pd.DataFrame:
    df = pd.DataFrame(index=raw.index)

    for canonical, source in mapping.items():
        if source is not None:
            df[canonical] = raw[source]

    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    for column in ["text", "action", "image"]:
        if column not in df:
            df[column] = ""
        df[column] = df[column].fillna("").astype(str)

    for column in ["terminated", "truncated"]:
        if column not in df:
            df[column] = False
        else:
            df[column] = (
                df[column]
                .fillna(False)
                .astype(str)
                .str.strip()
                .str.lower()
                .isin({"true", "1", "yes"})
            )

    invalid = df[REQUIRED_COLUMNS].isna().any(axis=1)
    if invalid.any():
        LOGGER.warning(
            "Dropping %d rows containing invalid required numerical values.",
            int(invalid.sum()),
        )
        LOGGER.debug("Invalid rows:\n%s", df.loc[invalid].to_string())
        df = df.loc[~invalid].copy()

    df["episode"] = df["episode"].astype(int)
    df["step"] = df["step"].astype(int)
    df = df.sort_values(["episode", "step"]).reset_index(drop=True)

    return df


def add_terminal_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_last_step"] = False
    last_rows = df.groupby("episode", sort=False).tail(1).index
    df.loc[last_rows, "is_last_step"] = True

    has_explicit_flags = bool(df["terminated"].any() or df["truncated"].any())
    if has_explicit_flags:
        df["terminal_for_analysis"] = df["terminated"] | df["truncated"]
        LOGGER.info("Using explicit Terminated/Truncated columns.")
    else:
        df["terminal_for_analysis"] = df["is_last_step"]
        LOGGER.warning(
            "No explicit terminal flags were found. "
            "The final row of every episode is treated as terminal."
        )

    df["successful_terminal"] = (
        df["terminal_for_analysis"] & (df["step_reward"] > 0)
    )
    return df


def validate_dataframe(df: pd.DataFrame, gamma: float) -> pd.DataFrame:
    """Validate formulas and return an episode-level diagnostics table."""

    LOGGER.info(
        "Loaded %d rows across %d episodes.",
        len(df),
        df["episode"].nunique(),
    )

    duplicates = df.duplicated(["episode", "step"], keep=False)
    if duplicates.any():
        LOGGER.error(
            "Duplicated episode-step pairs detected:\n%s",
            df.loc[duplicates, ["episode", "step"]].to_string(index=False),
        )

    diagnostics: list[dict[str, Any]] = []

    for episode, group in df.groupby("episode", sort=True):
        group = group.sort_values("step")
        steps = group["step"].to_numpy()
        expected_steps = np.arange(steps.min(), steps.max() + 1)
        missing_steps = sorted(set(expected_steps) - set(steps))

        cumulative_expected = group["step_reward"].cumsum().to_numpy()
        cumulative_error = float(
            np.max(
                np.abs(
                    cumulative_expected
                    - group["cumulative_reward"].to_numpy()
                )
            )
        )

        value_change_expected = (
            group["critic_after"].to_numpy()
            - group["critic_before"].to_numpy()
        )
        value_change_error = float(
            np.max(
                np.abs(
                    value_change_expected
                    - group["value_change"].to_numpy()
                )
            )
        )

        td_expected = (
            group["step_reward"].to_numpy()
            + gamma * group["critic_after"].to_numpy()
            - group["critic_before"].to_numpy()
        )
        td_error_formula_error = float(
            np.max(np.abs(td_expected - group["td_error"].to_numpy()))
        )

        rewards = group["step_reward"].to_numpy()
        calculated_returns = np.zeros(len(group), dtype=float)
        running = 0.0
        for i in range(len(group) - 1, -1, -1):
            running = rewards[i] + gamma * running
            calculated_returns[i] = running

        return_formula_error = float(
            np.max(
                np.abs(
                    calculated_returns
                    - group["discounted_return"].to_numpy()
                )
            )
        )

        if len(group) > 1:
            chain_error = float(
                np.max(
                    np.abs(
                        group["critic_after"].iloc[:-1].to_numpy()
                        - group["critic_before"].iloc[1:].to_numpy()
                    )
                )
            )
        else:
            chain_error = 0.0

        record = {
            "episode": int(episode),
            "rows": int(len(group)),
            "first_step": int(steps.min()),
            "last_step": int(steps.max()),
            "missing_steps": ",".join(map(str, missing_steps)),
            "final_cumulative_reward": float(
                group["cumulative_reward"].iloc[-1]
            ),
            "successful_terminal": bool(
                group["successful_terminal"].iloc[-1]
            ),
            "cumulative_formula_max_error": cumulative_error,
            "value_change_formula_max_error": value_change_error,
            "td_formula_max_error": td_error_formula_error,
            "discounted_return_formula_max_error": return_formula_error,
            "critic_chain_max_error": chain_error,
            "initial_critic": float(group["critic_before"].iloc[0]),
            "initial_observed_return": float(
                group["discounted_return"].iloc[0]
            ),
            "initial_critic_minus_return": float(
                group["critic_before"].iloc[0]
                - group["discounted_return"].iloc[0]
            ),
        }
        diagnostics.append(record)

        LOGGER.info(
            "Episode %s | rows=%d | steps=%d-%d | final reward=%.6f | "
            "success=%s",
            episode,
            len(group),
            steps.min(),
            steps.max(),
            record["final_cumulative_reward"],
            record["successful_terminal"],
        )
        LOGGER.debug(
            "Episode %s formula errors | cumulative=%.10g | "
            "value_change=%.10g | TD=%.10g | return=%.10g | chain=%.10g",
            episode,
            cumulative_error,
            value_change_error,
            td_error_formula_error,
            return_formula_error,
            chain_error,
        )

        if missing_steps:
            LOGGER.warning(
                "Episode %s is missing steps: %s",
                episode,
                missing_steps,
            )

    diagnostics_df = pd.DataFrame(diagnostics)

    tolerance = 1e-5
    error_columns = [
        "cumulative_formula_max_error",
        "value_change_formula_max_error",
        "td_formula_max_error",
        "discounted_return_formula_max_error",
        "critic_chain_max_error",
    ]
    failures = diagnostics_df[
        diagnostics_df[error_columns].max(axis=1) > tolerance
    ]

    if failures.empty:
        LOGGER.info(
            "CSV formula validation PASSED at tolerance %.1e.",
            tolerance,
        )
    else:
        LOGGER.error(
            "CSV formula validation FAILED for %d episodes:\n%s",
            len(failures),
            failures.to_string(index=False),
        )

    return diagnostics_df


def build_initial_windows(
    df: pd.DataFrame,
    min_window_size: int,
) -> list[Window]:
    """
    Start from one atomic window per step.

    Dynamic segmentation will later merge consecutive atomic windows.
    The minimum window size is enforced only after segmentation, so a
    boundary such as steps 2-3 is possible.
    """
    if min_window_size < 2:
        raise ValueError("--min-window-size must be at least 2.")

    windows: list[Window] = []

    for episode, group in df.groupby("episode", sort=True):
        group = group.sort_values("step")

        episode_windows: list[Window] = []

        for number, row_index in enumerate(group.index, start=1):
            episode_windows.append(
                Window(
                    window_id=f"E{episode}_S{number}",
                    episode=int(episode),
                    row_indices=[int(row_index)],
                )
            )

        windows.extend(episode_windows)

        LOGGER.info(
            "Episode %s atomic initialization: %d steps -> %d one-step atoms.",
            episode,
            len(group),
            len(episode_windows),
        )

    return windows


def safe_action_name(action: str) -> str:
    cleaned = "".join(
        character if character.isalnum() else "_"
        for character in action.strip().lower()
    )
    return "_".join(part for part in cleaned.split("_") if part)


def summarize_window(
    window: Window,
    df: pd.DataFrame,
    all_actions: list[str],
    include_action_features: bool,
) -> dict[str, Any]:
    rows = df.loc[window.row_indices].sort_values("step")
    terminal_mask = rows["terminal_for_analysis"].to_numpy(dtype=bool)

    raw_td = rows["td_error"].to_numpy(dtype=float)
    raw_value_change = rows["value_change"].to_numpy(dtype=float)

    # Terminal transitions force V(s') to zero. Their large negative value
    # change is a termination artifact, not an ordinary setback.
    nonterminal_td = raw_td[~terminal_mask]
    nonterminal_value_change = raw_value_change[~terminal_mask]

    if nonterminal_td.size == 0:
        nonterminal_td = np.array([0.0])
    if nonterminal_value_change.size == 0:
        nonterminal_value_change = np.array([0.0])

    actions = rows["action"].tolist()
    action_counts = Counter(actions)
    length = len(rows)

    summary: dict[str, Any] = {
        "window_id": window.window_id,
        "episode": int(window.episode),
        "start_step": int(rows["step"].iloc[0]),
        "end_step": int(rows["step"].iloc[-1]),
        "length": int(length),
        "sum_step_reward": float(rows["step_reward"].sum()),
        "cumulative_start": float(rows["cumulative_reward"].iloc[0]),
        "cumulative_end": float(rows["cumulative_reward"].iloc[-1]),
        "critic_start": float(rows["critic_before"].iloc[0]),
        "critic_end_raw": float(rows["critic_after"].iloc[-1]),
        "net_value_change_raw": float(
            rows["critic_after"].iloc[-1]
            - rows["critic_before"].iloc[0]
        ),
        "mean_value_change_nonterminal": float(
            np.mean(nonterminal_value_change)
        ),
        "std_value_change_nonterminal": float(
            np.std(nonterminal_value_change)
        ),
        "mean_abs_value_change_nonterminal": float(
            np.mean(np.abs(nonterminal_value_change))
        ),
        "max_abs_value_change_nonterminal": float(
            np.max(np.abs(nonterminal_value_change))
        ),
        "mean_td_nonterminal": float(np.mean(nonterminal_td)),
        "std_td_nonterminal": float(np.std(nonterminal_td)),
        "mean_abs_td_nonterminal": float(
            np.mean(np.abs(nonterminal_td))
        ),
        "max_abs_td_nonterminal": float(
            np.max(np.abs(nonterminal_td))
        ),
        "return_start": float(rows["discounted_return"].iloc[0]),
        "return_end": float(rows["discounted_return"].iloc[-1]),
        "critic_error_start": float(
            rows["critic_before"].iloc[0]
            - rows["discounted_return"].iloc[0]
        ),
        "critic_error_mean": float(
            np.mean(
                rows["critic_before"].to_numpy()
                - rows["discounted_return"].to_numpy()
            )
        ),
        "terminal_flag": int(rows["terminal_for_analysis"].any()),
        "success_flag": int(rows["successful_terminal"].any()),
        "positive_td_fraction": float(
            np.mean(nonterminal_td > 0)
        ),
        "negative_td_fraction": float(
            np.mean(nonterminal_td < 0)
        ),
        "unique_action_count": int(len(action_counts)),
        "dominant_action": (
            action_counts.most_common(1)[0][0]
            if action_counts
            else ""
        ),
        "dominant_action_fraction": (
            action_counts.most_common(1)[0][1] / length
            if action_counts
            else 0.0
        ),
        "actions_sequence": " | ".join(actions),
        "images_sequence": " | ".join(rows["image"].tolist()),
        "captions_sequence": " || ".join(
            text.replace("\n", " ")
            for text in rows["text"].tolist()
        ),
    }

    if include_action_features:
        for action in all_actions:
            summary[
                f"action_fraction__{safe_action_name(action)}"
            ] = action_counts[action] / length

    return summary


def windows_to_dataframe(
    windows: list[Window],
    df: pd.DataFrame,
    all_actions: list[str],
    include_action_features: bool,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            summarize_window(
                window,
                df,
                all_actions,
                include_action_features,
            )
            for window in windows
        ]
    )


def select_feature_columns(
    windows_df: pd.DataFrame,
) -> list[str]:
    base_features = [
        "length",
        "sum_step_reward",
        "critic_start",
        "net_value_change_raw",
        "mean_value_change_nonterminal",
        "std_value_change_nonterminal",
        "mean_abs_value_change_nonterminal",
        "max_abs_value_change_nonterminal",
        "mean_td_nonterminal",
        "std_td_nonterminal",
        "mean_abs_td_nonterminal",
        "max_abs_td_nonterminal",
        "return_start",
        "critic_error_start",
        "critic_error_mean",
        "terminal_flag",
        "success_flag",
        "positive_td_fraction",
        "negative_td_fraction",
        "unique_action_count",
        "dominant_action_fraction",
    ]
    action_features = [
        column
        for column in windows_df.columns
        if column.startswith("action_fraction__")
    ]
    return [
        column
        for column in base_features + action_features
        if column in windows_df.columns
    ]


def apply_feature_weights(
    matrix: np.ndarray,
    feature_columns: list[str],
) -> np.ndarray:
    """
    Weight features after standardization.

    Action patterns and terminal/success semantics receive greater weight.
    Raw critic-related values remain useful but are not allowed to dominate.
    """
    weighted = matrix.copy()

    for index, feature in enumerate(feature_columns):
        weight = 1.0

        if feature.startswith("action_fraction__"):
            weight = 1.5
        elif feature in {"terminal_flag", "success_flag"}:
            weight = 2.0
        elif feature in {
            "mean_abs_td_nonterminal",
            "max_abs_td_nonterminal",
            "mean_abs_value_change_nonterminal",
            "max_abs_value_change_nonterminal",
        }:
            weight = 1.25
        elif feature in {
            "critic_start",
            "return_start",
            "critic_error_start",
            "critic_error_mean",
        }:
            weight = 0.75
        elif feature == "length":
            weight = 0.5

        weighted[:, index] *= weight

    return weighted


def fit_feature_space(
    windows_df: pd.DataFrame,
    feature_columns: list[str],
) -> tuple[StandardScaler, np.ndarray]:
    values = (
        windows_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )

    scaler = StandardScaler()
    standardized = scaler.fit_transform(values)
    weighted = apply_feature_weights(
        standardized,
        feature_columns,
    )
    return scaler, weighted


def transform_feature_space(
    windows_df: pd.DataFrame,
    feature_columns: list[str],
    scaler: StandardScaler,
) -> np.ndarray:
    values = (
        windows_df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )
    standardized = scaler.transform(values)
    return apply_feature_weights(
        standardized,
        feature_columns,
    )


def merge_two_windows(
    left: Window,
    right: Window,
    merge_number: int,
) -> Window:
    if left.episode != right.episode:
        raise ValueError("Cannot merge windows from different episodes.")

    return Window(
        window_id=f"E{left.episode}_M{merge_number}",
        episode=left.episode,
        row_indices=left.row_indices + right.row_indices,
    )


def select_local_segmentation_features(
    windows_df: pd.DataFrame,
) -> list[str]:
    """
    Small feature set used only for within-episode segmentation.

    The goal here is to identify whether consecutive steps belong to the
    same event, not to globally classify the event.
    """
    base_features = [
        "mean_value_change_nonterminal",
        "mean_abs_value_change_nonterminal",
        "mean_td_nonterminal",
        "mean_abs_td_nonterminal",
        "terminal_flag",
        "success_flag",
    ]

    action_features = [
        column
        for column in windows_df.columns
        if column.startswith("action_fraction__")
    ]

    return [
        column
        for column in base_features + action_features
        if column in windows_df.columns
    ]


def segment_episode_dynamic_programming(
    episode_windows,
    vectors,
    min_window_size=2,
    max_window_size=8,
    boundary_weight=0.75,
    window_penalty=0.4,
):
    """
    Segment one episode into contiguous windows using dynamic programming.

    Objective:
    - minimize within-window dispersion
    - prefer cuts at strong local boundaries
    - avoid over-segmentation with a per-window penalty
    """
    n = len(episode_windows)
    if n == 0:
        return []

    if n <= min_window_size:
        return [(0, n - 1)]

    max_window_size = max(min_window_size, int(max_window_size))

    # Adjacent boundary strengths (larger means stronger cut candidate).
    boundary_strength = np.zeros(max(0, n - 1), dtype=float)
    if n > 1:
        boundary_strength = np.linalg.norm(
            vectors[1:] - vectors[:-1],
            axis=1,
        )

    prefix_sum = np.vstack(
        [
            np.zeros((1, vectors.shape[1]), dtype=float),
            np.cumsum(vectors, axis=0),
        ]
    )
    prefix_sq = np.concatenate(
        [[0.0], np.cumsum(np.sum(vectors * vectors, axis=1))]
    )

    def window_dispersion(start: int, end: int) -> float:
        """Average squared distance to the window mean for [start, end]."""
        length = end - start + 1
        window_sum = prefix_sum[end + 1] - prefix_sum[start]
        window_sq = prefix_sq[end + 1] - prefix_sq[start]
        mean_sq = float(np.dot(window_sum, window_sum)) / length
        sse = max(0.0, window_sq - mean_sq)
        return sse / length

    inf = float("inf")
    dp = [inf] * (n + 1)
    prev = [-1] * (n + 1)
    dp[0] = 0.0

    for end_exclusive in range(1, n + 1):
        for length in range(min_window_size, max_window_size + 1):
            start = end_exclusive - length
            if start < 0:
                continue

            if dp[start] == inf:
                continue

            end = end_exclusive - 1
            cost = dp[start] + window_dispersion(start, end) + window_penalty

            # Reward placing a cut before this window if boundary is strong.
            if start > 0:
                cost -= boundary_weight * float(boundary_strength[start - 1])

            if cost < dp[end_exclusive]:
                dp[end_exclusive] = cost
                prev[end_exclusive] = start

    # Fallback: if strict [min,max] does not cover the episode exactly,
    # allow one final shorter tail window.
    if prev[n] == -1:
        for tail_start in range(max(0, n - (min_window_size - 1)), n):
            if dp[tail_start] == inf:
                continue
            tail_end = n - 1
            cost = dp[tail_start] + window_dispersion(tail_start, tail_end)
            if tail_start > 0:
                cost -= boundary_weight * float(
                    boundary_strength[tail_start - 1]
                )
            cost += window_penalty

            if cost < dp[n]:
                dp[n] = cost
                prev[n] = tail_start

    if prev[n] == -1:
        return [(0, n - 1)]

    segments = []
    cursor = n
    while cursor > 0:
        start = prev[cursor]
        if start < 0:
            return [(0, n - 1)]
        segments.append((start, cursor - 1))
        cursor = start

    segments.reverse()
    return segments


def merge_adjacent_windows(
    initial_windows: list[Window],
    df: pd.DataFrame,
    all_actions: list[str],
    include_action_features: bool,
    within_threshold: float,
    min_window_size: int,
) -> tuple[list[Window], pd.DataFrame]:
    """
    Dynamically segment each episode with a single DP pass.

    The DP objective balances three terms:
    - window compactness in local feature space,
    - boundary strength between adjacent atoms,
    - a penalty per window to avoid over-segmentation.
    """
    atomic_df = windows_to_dataframe(
        initial_windows,
        df,
        all_actions,
        include_action_features,
    )

    local_features = select_local_segmentation_features(atomic_df)

    LOGGER.info(
        "Within-episode segmentation uses %d local features: %s",
        len(local_features),
        local_features,
    )

    scaler, _ = fit_feature_space(
        atomic_df,
        local_features,
    )

    final_windows: list[Window] = []
    merge_log: list[dict[str, Any]] = []
    merge_number = 0

    by_episode: dict[int, list[Window]] = {}

    for window in initial_windows:
        by_episode.setdefault(window.episode, []).append(window)

    for episode, windows in sorted(by_episode.items()):
        windows = sorted(
            windows,
            key=lambda window: min(window.row_indices),
        )

        LOGGER.info(
            "Episode %s DP segmentation starts with %d atomic steps.",
            episode,
            len(windows),
        )

        current_df = windows_to_dataframe(
            windows,
            df,
            all_actions,
            include_action_features,
        )
        vectors = transform_feature_space(
            current_df,
            local_features,
            scaler,
        )

        segment_indices = segment_episode_dynamic_programming(
            windows,
            vectors,
            min_window_size=min_window_size,
            max_window_size=max(8, min_window_size),
            boundary_weight=0.75,
            window_penalty=0.4,
        )

        segmented_windows: list[Window] = []

        for segment_number, (start_idx, end_idx) in enumerate(
            segment_indices,
            start=1,
        ):
            segment_parts = windows[start_idx : end_idx + 1]

            merged_rows: list[int] = []
            for part in segment_parts:
                merged_rows.extend(part.row_indices)

            segment_window = Window(
                window_id=f"E{episode}_DP{segment_number}",
                episode=int(episode),
                row_indices=merged_rows,
            )
            segmented_windows.append(segment_window)

            segment_summary = summarize_window(
                segment_window,
                df,
                all_actions,
                include_action_features,
            )

            merge_log.append(
                {
                    "episode": episode,
                    "phase": "dp_segment",
                    "segment_number": segment_number,
                    "start_idx": start_idx,
                    "end_idx": end_idx,
                    "window_id": segment_window.window_id,
                    "start_step": int(segment_summary["start_step"]),
                    "end_step": int(segment_summary["end_step"]),
                    "length": int(segment_summary["length"]),
                    "actions": segment_summary["actions_sequence"],
                }
            )

        windows = segmented_windows

        final_windows.extend(windows)

        final_df = windows_to_dataframe(
            windows,
            df,
            all_actions,
            include_action_features,
        )

        LOGGER.info(
            "Episode %s final dynamic segmentation: %d windows: %s",
            episode,
            len(windows),
            [
                (
                    int(row.start_step),
                    int(row.end_step),
                    int(row.length),
                )
                for row in final_df.itertuples()
            ],
        )

    return final_windows, pd.DataFrame(merge_log)


def hierarchical_cluster_windows(
    windows_df: pd.DataFrame,
    feature_columns: list[str],
    global_threshold: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    if len(windows_df) == 0:
        raise ValueError("No windows were produced.")

    scaler, vectors = fit_feature_space(
        windows_df,
        feature_columns,
    )

    feature_stats = pd.DataFrame(
        {
            "feature": feature_columns,
            "mean": scaler.mean_,
            "scale": scaler.scale_,
        }
    )

    if len(windows_df) == 1:
        labels = np.array([1], dtype=int)
        linkage_matrix = np.empty((0, 4), dtype=float)
    else:
        linkage_matrix = linkage(
            vectors,
            method="average",
            metric="euclidean",
        )
        labels = fcluster(
            linkage_matrix,
            t=global_threshold,
            criterion="distance",
        )

    output = windows_df.copy()
    output["global_cluster"] = labels

    LOGGER.info(
        "Global hierarchical clustering produced %d clusters "
        "from %d windows at threshold %.6f.",
        len(np.unique(labels)),
        len(output),
        global_threshold,
    )

    for cluster_id, group in output.groupby(
        "global_cluster",
        sort=True,
    ):
        LOGGER.info(
            "Cluster %s | windows=%d | episodes=%s | ranges=%s | "
            "dominant actions=%s",
            cluster_id,
            len(group),
            sorted(group["episode"].unique().tolist()),
            [
                f"E{row.episode}:{row.start_step}-{row.end_step}"
                for row in group.itertuples()
            ],
            group["dominant_action"].value_counts().to_dict(),
        )

    return output, vectors, linkage_matrix, feature_stats


def build_similarity_graph(
    clustered_df: pd.DataFrame,
    vectors: np.ndarray,
    neighbors: int,
    edge_threshold: float,
) -> tuple[nx.Graph, pd.DataFrame]:
    graph = nx.Graph()

    for index, row in clustered_df.reset_index(drop=True).iterrows():
        graph.add_node(
            row["window_id"],
            episode=int(row["episode"]),
            start_step=int(row["start_step"]),
            end_step=int(row["end_step"]),
            length=int(row["length"]),
            cluster=int(row["global_cluster"]),
            dominant_action=str(row["dominant_action"]),
            terminal=int(row["terminal_flag"]),
            success=int(row["success_flag"]),
        )

    edge_records: list[dict[str, Any]] = []
    clustered_df = clustered_df.reset_index(drop=True)

    for cluster_id, group in clustered_df.groupby(
        "global_cluster",
        sort=True,
    ):
        indices = group.index.to_numpy()
        if len(indices) < 2:
            continue

        cluster_vectors = vectors[indices]
        distances = squareform(
            pdist(cluster_vectors, metric="euclidean")
        )

        for local_i, global_i in enumerate(indices):
            candidate_order = np.argsort(distances[local_i])
            added = 0

            for local_j in candidate_order:
                if local_i == local_j:
                    continue

                distance = float(distances[local_i, local_j])
                if distance > edge_threshold:
                    continue

                global_j = int(indices[local_j])
                source = clustered_df.loc[global_i, "window_id"]
                target = clustered_df.loc[global_j, "window_id"]

                if graph.has_edge(source, target):
                    continue

                similarity = math.exp(-0.5 * distance**2)
                graph.add_edge(
                    source,
                    target,
                    distance=distance,
                    similarity=similarity,
                    cluster=int(cluster_id),
                )
                edge_records.append(
                    {
                        "source": source,
                        "target": target,
                        "global_cluster": int(cluster_id),
                        "distance": distance,
                        "similarity": similarity,
                    }
                )
                added += 1

                if added >= neighbors:
                    break

    LOGGER.info(
        "Graph created with %d nodes and %d edges.",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    return graph, pd.DataFrame(edge_records)


def component_table(
    graph: nx.Graph,
    clustered_df: pd.DataFrame,
    min_component_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lookup = clustered_df.set_index("window_id")
    component_rows: list[dict[str, Any]] = []
    membership_rows: list[dict[str, Any]] = []

    components = sorted(
        nx.connected_components(graph),
        key=lambda component: (-len(component), sorted(component)),
    )

    for component_id, nodes in enumerate(components, start=1):
        node_list = sorted(nodes)
        rows = lookup.loc[node_list]
        recurring = len(node_list) >= min_component_size
        episode_count = int(rows["episode"].nunique())

        component_rows.append(
            {
                "component_id": component_id,
                "size": len(node_list),
                "recurring": recurring,
                "episode_count": episode_count,
                "episodes": ",".join(
                    map(
                        str,
                        sorted(rows["episode"].unique().tolist()),
                    )
                ),
                "clusters": ",".join(
                    map(
                        str,
                        sorted(
                            rows["global_cluster"]
                            .unique()
                            .tolist()
                        ),
                    )
                ),
                "dominant_actions": json.dumps(
                    rows["dominant_action"]
                    .value_counts()
                    .to_dict()
                ),
                "mean_internal_td_magnitude": float(
                    rows["mean_abs_td_nonterminal"].mean()
                ),
                "contains_terminal": bool(
                    rows["terminal_flag"].any()
                ),
                "contains_success": bool(
                    rows["success_flag"].any()
                ),
                "windows": " | ".join(node_list),
            }
        )

        for node in node_list:
            membership_rows.append(
                {
                    "component_id": component_id,
                    "window_id": node,
                    "recurring": recurring,
                }
            )

        LOGGER.info(
            "Component %d | size=%d | recurring=%s | episodes=%s | "
            "windows=%s",
            component_id,
            len(node_list),
            recurring,
            sorted(rows["episode"].unique().tolist()),
            node_list,
        )

    return (
        pd.DataFrame(component_rows),
        pd.DataFrame(membership_rows),
    )


def save_linkage_matrix(
    linkage_matrix: np.ndarray,
    path: Path,
) -> None:
    if linkage_matrix.size == 0:
        pd.DataFrame(
            columns=[
                "left_cluster",
                "right_cluster",
                "distance",
                "new_cluster_size",
            ]
        ).to_csv(path, index=False)
        return

    pd.DataFrame(
        linkage_matrix,
        columns=[
            "left_cluster",
            "right_cluster",
            "distance",
            "new_cluster_size",
        ],
    ).to_csv(path, index=False)


def run_pipeline(args: argparse.Namespace) -> None:
    csv_path = Path(args.csv).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    configure_logging(output_dir, args.verbose)

    LOGGER.info("Input CSV: %s", csv_path)
    LOGGER.info("Output directory: %s", output_dir)
    LOGGER.info(
        "Parameters | gamma=%.6f | min_window=%d | "
        "within_threshold=%.6f | global_threshold=%.6f | "
        "neighbors=%d",
        args.gamma,
        args.min_window_size,
        args.within_threshold,
        args.global_threshold,
        args.neighbors,
    )

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    raw = pd.read_csv(csv_path)
    LOGGER.info("Original CSV columns: %s", list(raw.columns))

    mapping = resolve_columns(raw)
    LOGGER.info("Resolved column mapping: %s", mapping)

    steps_df = canonicalize_dataframe(raw, mapping)
    steps_df = add_terminal_flags(steps_df)

    episode_diagnostics = validate_dataframe(
        steps_df,
        args.gamma,
    )
    episode_diagnostics.to_csv(
        output_dir / "episode_diagnostics.csv",
        index=False,
    )
    steps_df.to_csv(
        output_dir / "canonical_steps.csv",
        index=False,
    )

    all_actions = sorted(
        action
        for action in steps_df["action"].unique().tolist()
        if action.strip()
    )
    LOGGER.info(
        "Discovered %d action labels: %s",
        len(all_actions),
        all_actions,
    )

    include_action_features = not args.no_action_features

    initial_windows = build_initial_windows(
        steps_df,
        args.min_window_size,
    )
    initial_windows_df = windows_to_dataframe(
        initial_windows,
        steps_df,
        all_actions,
        include_action_features,
    )
    initial_windows_df.to_csv(
        output_dir / "initial_windows.csv",
        index=False,
    )
    LOGGER.info(
        "Saved %d atomic step windows before dynamic segmentation.",
        len(initial_windows_df),
    )

    final_windows, merge_log = merge_adjacent_windows(
        initial_windows,
        steps_df,
        all_actions,
        include_action_features,
        args.within_threshold,
        args.min_window_size,
    )
    merge_log.to_csv(
        output_dir / "within_episode_merge_log.csv",
        index=False,
    )

    final_windows_df = windows_to_dataframe(
        final_windows,
        steps_df,
        all_actions,
        include_action_features,
    )
    final_windows_df.to_csv(
        output_dir / "final_windows_before_clustering.csv",
        index=False,
    )

    feature_columns = select_feature_columns(final_windows_df)
    LOGGER.info(
        "Using %d clustering features: %s",
        len(feature_columns),
        feature_columns,
    )

    (
        clustered_df,
        vectors,
        linkage_matrix,
        feature_stats,
    ) = hierarchical_cluster_windows(
        final_windows_df,
        feature_columns,
        args.global_threshold,
    )

    clustered_df.to_csv(
        output_dir / "clustered_windows.csv",
        index=False,
    )
    feature_stats.to_csv(
        output_dir / "feature_scaling.csv",
        index=False,
    )
    save_linkage_matrix(
        linkage_matrix,
        output_dir / "hierarchical_linkage.csv",
    )

    vector_df = pd.DataFrame(
        vectors,
        columns=[f"z__{column}" for column in feature_columns],
    )
    vector_df.insert(
        0,
        "window_id",
        clustered_df["window_id"].to_numpy(),
    )
    vector_df.to_csv(
        output_dir / "standardized_weighted_vectors.csv",
        index=False,
    )

    edge_threshold = (
        args.global_threshold
        if args.edge_threshold is None
        else args.edge_threshold
    )

    graph, edges_df = build_similarity_graph(
        clustered_df,
        vectors,
        args.neighbors,
        edge_threshold,
    )
    edges_df.to_csv(
        output_dir / "graph_edges.csv",
        index=False,
    )
    nx.write_graphml(
        graph,
        output_dir / "event_similarity_graph.graphml",
    )

    components_df, memberships_df = component_table(
        graph,
        clustered_df,
        args.min_component_size,
    )
    components_df.to_csv(
        output_dir / "connected_components.csv",
        index=False,
    )
    memberships_df.to_csv(
        output_dir / "component_memberships.csv",
        index=False,
    )

    summary = {
        "input_csv": str(csv_path),
        "step_rows": int(len(steps_df)),
        "episodes": int(steps_df["episode"].nunique()),
        "initial_windows": int(len(initial_windows_df)),
        "final_windows": int(len(final_windows_df)),
        "global_clusters": int(
            clustered_df["global_cluster"].nunique()
        ),
        "graph_nodes": int(graph.number_of_nodes()),
        "graph_edges": int(graph.number_of_edges()),
        "connected_components": int(
            nx.number_connected_components(graph)
        ),
        "recurring_components": int(
            components_df["recurring"].sum()
            if not components_df.empty
            else 0
        ),
        "parameters": {
            "gamma": args.gamma,
            "min_window_size": args.min_window_size,
            "within_threshold": args.within_threshold,
            "global_threshold": args.global_threshold,
            "edge_threshold": edge_threshold,
            "neighbors": args.neighbors,
            "min_component_size": args.min_component_size,
            "action_features": include_action_features,
        },
        "feature_columns": feature_columns,
    }

    with (output_dir / "run_summary.json").open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    LOGGER.info("=" * 72)
    LOGGER.info("PIPELINE COMPLETED SUCCESSFULLY")
    LOGGER.info(json.dumps(summary, indent=2))
    LOGGER.info("=" * 72)
    LOGGER.info(
        "Most useful files to paste back for analysis:\n"
        "1. debug.log\n"
        "2. run_summary.json\n"
        "3. episode_diagnostics.csv\n"
        "4. within_episode_merge_log.csv\n"
        "5. clustered_windows.csv\n"
        "6. connected_components.csv"
    )


def main() -> int:
    try:
        args = parse_args()
        run_pipeline(args)
        return 0
    except Exception:
        LOGGER.exception("PIPELINE FAILED")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

output_path = Path("trajectory_event_graph.py")
output_path.write_text(script, encoding="utf-8")
print(f"Created: {output_path}")
print(f"Lines: {len(script.splitlines())}")
