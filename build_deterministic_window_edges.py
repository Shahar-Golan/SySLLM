#!/usr/bin/env python3
"""Create deterministic weighted graph edges from retrieved window pairs.

Input
-----
The JSON produced by ``build_window_candidate_pairs.py``.

Output
------
A graph-ready JSON containing:
- the compact window nodes,
- one deterministic weight for every retained pair,
- a transparent component-score breakdown,
- deterministic agreements, disagreements, and penalties,
- score-distribution statistics for later threshold selection.

The script does not call an LLM and does not choose the final graph threshold.
By default it creates edges only for mutual top-q candidate pairs.

Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

DEFAULT_WEIGHTS = {
    "action_structure": 0.32,
    "goal_context": 0.25,
    "semantic_context": 0.18,
    "outcome": 0.15,
    "temporal_shape": 0.05,
    "critic": 0.05,
}

NONE_TERMINAL = {"", "none", "unknown", "nonterminal", "not_terminal"}
INTERACTIONS = {"pickup", "drop", "toggle", "done"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read window_candidate_pairs.json and assign deterministic weighted "
            "edges to retained window pairs."
        )
    )
    parser.add_argument("--input", required=True, help="Path to window_candidate_pairs.json")
    parser.add_argument("--output", required=True, help="Path for weighted_window_edges.json")
    parser.add_argument(
        "--include-non-mutual",
        action="store_true",
        help=(
            "Also score non-mutual retained pairs. By default only mutual top-q "
            "pairs become candidate edges."
        ),
    )
    parser.add_argument(
        "--non-mutual-factor",
        type=float,
        default=0.90,
        help=(
            "Reliability multiplier for non-mutual pairs when included "
            "(default: 0.90)."
        ),
    )
    parser.add_argument(
        "--include-terminal-critic",
        action="store_true",
        help=(
            "Include raw terminal net-value changes in critic similarity. "
            "By default terminal reset artifacts are excluded."
        ),
    )
    parser.add_argument(
        "--weights",
        nargs=6,
        type=float,
        metavar=("ACTION", "GOAL", "SEMANTIC", "OUTCOME", "TEMPORAL", "CRITIC"),
        help=(
            "Optional component weights, normalized automatically. Default: "
            "0.32 0.25 0.18 0.15 0.05 0.05"
        ),
    )
    return parser.parse_args()


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def normalized_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def normalized_weights(raw: Sequence[float] | None) -> dict[str, float]:
    if raw is None:
        return dict(DEFAULT_WEIGHTS)
    if len(raw) != 6 or any(value < 0 for value in raw):
        raise ValueError("Exactly six non-negative weights are required")
    total = sum(raw)
    if total <= 0:
        raise ValueError("At least one weight must be positive")
    names = list(DEFAULT_WEIGHTS)
    return {name: value / total for name, value in zip(names, raw)}


def sequence_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, list(left), list(right), autojunk=False).ratio()


def cosine_dict(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 1.0
    dot = sum(safe_float(left.get(key)) * safe_float(right.get(key)) for key in keys)
    norm_left = math.sqrt(sum(safe_float(left.get(key)) ** 2 for key in keys))
    norm_right = math.sqrt(sum(safe_float(right.get(key)) ** 2 for key in keys))
    if norm_left == 0 and norm_right == 0:
        return 1.0
    if norm_left == 0 or norm_right == 0:
        return 0.0
    return clamp01(dot / (norm_left * norm_right))


def ratio_similarity(left: float, right: float) -> float:
    left, right = abs(left), abs(right)
    if left == 0 and right == 0:
        return 1.0
    return min(left, right) / max(left, right, 1e-12)


def jaccard(left: Iterable[str], right: Iterable[str], empty_score: float = 1.0) -> float:
    a = {normalized_text(item) for item in left if normalized_text(item)}
    b = {normalized_text(item) for item in right if normalized_text(item)}
    if not a and not b:
        return empty_score
    return len(a & b) / len(a | b)


def build_idf_weights(nodes: Mapping[str, Mapping[str, Any]], field: str) -> dict[str, float]:
    df: Counter[str] = Counter()
    for node in nodes.values():
        values = node.get(field, [])
        if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
            df.update({normalized_text(value) for value in values if normalized_text(value)})
    n = max(len(nodes), 1)
    return {token: math.log((n + 1) / (count + 1)) + 1.0 for token, count in df.items()}


def weighted_jaccard(
    left: Iterable[str],
    right: Iterable[str],
    token_weights: Mapping[str, float],
    empty_score: float = 1.0,
) -> float:
    a = {normalized_text(item) for item in left if normalized_text(item)}
    b = {normalized_text(item) for item in right if normalized_text(item)}
    if not a and not b:
        return empty_score
    union = a | b
    if not union:
        return empty_score
    numerator = sum(token_weights.get(token, 1.0) for token in a & b)
    denominator = sum(token_weights.get(token, 1.0) for token in union)
    return numerator / denominator if denominator > 0 else empty_score


def normalized_terminal(node: Mapping[str, Any]) -> str:
    value = normalized_text(node.get("terminal_outcome"))
    return "none" if value in NONE_TERMINAL else value


def interaction_signature(node: Mapping[str, Any]) -> tuple[str, ...]:
    values = node.get("interaction_signature", [])
    return tuple(sorted(normalized_text(value) for value in values if normalized_text(value)))


def count_turns(node: Mapping[str, Any]) -> int:
    actions = node.get("run_length_actions", [])
    count = 0
    if isinstance(actions, Sequence):
        for item in actions:
            if not isinstance(item, Mapping):
                continue
            action = normalized_text(item.get("action"))
            if action in {"turn left", "turn right", "turn"}:
                count += safe_int(item.get("count"), 1)
    return count


def action_phase_count(node: Mapping[str, Any]) -> int:
    phases = node.get("compressed_abstract_actions", [])
    return len(phases) if isinstance(phases, Sequence) else 0


def normalize_bearing(value: Any) -> str:
    """Use mirror-invariant bearings for behavioral retrieval."""
    bearing = normalized_text(value)
    mapping = {
        "front_left": "front_side",
        "front right": "front_side",
        "front_right": "front_side",
        "front left": "front_side",
        "left": "side",
        "right": "side",
        "front": "front",
    }
    return mapping.get(bearing, bearing)


def progress_similarity(left: str, right: str) -> float:
    left, right = normalized_text(left), normalized_text(right)
    if left == right:
        return 1.0
    if "unknown" in {left, right}:
        return 0.25
    if {left, right} == {"closer", "farther"}:
        return 0.0
    if "unchanged" in {left, right}:
        return 0.35
    return 0.15


def robust_scale(values: Sequence[float]) -> float:
    if not values:
        return 1.0
    ordered = sorted(values)
    median = statistics.median(ordered)
    mad = statistics.median(abs(value - median) for value in ordered)
    return max(1.4826 * mad, statistics.pstdev(ordered) if len(ordered) > 1 else 0.0, 1e-6)


def critic_scales(nodes: Mapping[str, Mapping[str, Any]]) -> dict[str, float]:
    features = ["net_value_change", "mean_td_error", "max_abs_td_error"]
    return {
        feature: robust_scale(
            [safe_float(node.get("critic", {}).get(feature)) for node in nodes.values()]
        )
        for feature in features
    }


def action_score(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    details = {
        "histogram": cosine_dict(left.get("action_histogram", {}), right.get("action_histogram", {})),
        "compressed_sequence": sequence_similarity(
            left.get("compressed_abstract_actions", []), right.get("compressed_abstract_actions", [])
        ),
        "full_sequence": sequence_similarity(left.get("abstract_actions", []), right.get("abstract_actions", [])),
        "turn_count": ratio_similarity(count_turns(left), count_turns(right)),
        "length": ratio_similarity(safe_int(left.get("length")), safe_int(right.get("length"))),
    }
    total = (
        0.30 * details["histogram"]
        + 0.35 * details["compressed_sequence"]
        + 0.15 * details["full_sequence"]
        + 0.10 * details["turn_count"]
        + 0.10 * details["length"]
    )
    return clamp01(total), details


def goal_score(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    visible_left = bool(left.get("goal_visible"))
    visible_right = bool(right.get("goal_visible"))
    left_bearings = [normalize_bearing(value) for value in left.get("goal_bearings", [])]
    right_bearings = [normalize_bearing(value) for value in right.get("goal_bearings", [])]

    change_left = left.get("goal_distance_change")
    change_right = right.get("goal_distance_change")
    if change_left is None and change_right is None:
        distance = 1.0
    elif change_left is None or change_right is None:
        distance = 0.25
    else:
        distance = math.exp(-abs(abs(safe_float(change_left)) - abs(safe_float(change_right))) / 2.0)

    details = {
        "visibility": 1.0 if visible_left == visible_right else 0.0,
        "progress": progress_similarity(left.get("goal_progress", "unknown"), right.get("goal_progress", "unknown")),
        "bearing": jaccard(left_bearings, right_bearings, empty_score=1.0 if not visible_left and not visible_right else 0.5),
        "distance_change_magnitude": distance,
        "reorientation": 1.0 if bool(left.get("has_reorientation")) == bool(right.get("has_reorientation")) else 0.0,
    }
    total = (
        0.25 * details["visibility"]
        + 0.30 * details["progress"]
        + 0.20 * details["bearing"]
        + 0.15 * details["distance_change_magnitude"]
        + 0.10 * details["reorientation"]
    )
    return clamp01(total), details


def semantic_score(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    event_weights: Mapping[str, float],
    signal_weights: Mapping[str, float],
) -> tuple[float, dict[str, float]]:
    details = {
        "events": weighted_jaccard(
            left.get("semantic_events", []), right.get("semantic_events", []), event_weights, empty_score=0.5
        ),
        "boundary_signals": weighted_jaccard(
            left.get("boundary_signal_names", []), right.get("boundary_signal_names", []), signal_weights, empty_score=0.5
        ),
        "obstacle_types": jaccard(left.get("direct_obstacles", []), right.get("direct_obstacles", []), empty_score=0.5),
    }
    total = 0.65 * details["events"] + 0.25 * details["boundary_signals"] + 0.10 * details["obstacle_types"]
    return clamp01(total), details


def outcome_score(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    details = {
        "terminal_outcome": 1.0 if normalized_terminal(left) == normalized_terminal(right) else 0.0,
        "reward_category": 1.0 if normalized_text(left.get("reward_category")) == normalized_text(right.get("reward_category")) else 0.0,
        "terminal_flag": 1.0 if bool(left.get("is_terminal")) == bool(right.get("is_terminal")) else 0.0,
    }
    total = 0.50 * details["terminal_outcome"] + 0.30 * details["reward_category"] + 0.20 * details["terminal_flag"]
    return clamp01(total), details


def temporal_score(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[float, dict[str, float]]:
    details = {
        "window_length": ratio_similarity(safe_int(left.get("length")), safe_int(right.get("length"))),
        "action_phase_count": ratio_similarity(action_phase_count(left), action_phase_count(right)),
        "turn_count": ratio_similarity(count_turns(left), count_turns(right)),
    }
    total = 0.40 * details["window_length"] + 0.30 * details["action_phase_count"] + 0.30 * details["turn_count"]
    return clamp01(total), details


def critic_score(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    scales: Mapping[str, float],
    include_terminal_critic: bool,
) -> tuple[float, dict[str, float]]:
    features = ["mean_td_error", "max_abs_td_error"]
    if include_terminal_critic or not (bool(left.get("is_terminal")) or bool(right.get("is_terminal"))):
        features.append("net_value_change")
    details: dict[str, float] = {}
    for feature in features:
        a = safe_float(left.get("critic", {}).get(feature))
        b = safe_float(right.get("critic", {}).get(feature))
        details[feature] = math.exp(-abs(a - b) / scales.get(feature, 1.0))
    total = sum(details.values()) / len(details) if details else 0.5
    return clamp01(total), details


def compatibility_reason(left: Mapping[str, Any], right: Mapping[str, Any]) -> str | None:
    if bool(left.get("is_terminal")) != bool(right.get("is_terminal")):
        return "terminal_vs_nonterminal"
    if normalized_terminal(left) != normalized_terminal(right):
        return "different_terminal_outcomes"
    sig_left = interaction_signature(left)
    sig_right = interaction_signature(right)
    if bool(sig_left) != bool(sig_right):
        return "interaction_vs_noninteraction"
    if sig_left != sig_right:
        return "different_interaction_types"
    rewards = {normalized_text(left.get("reward_category")), normalized_text(right.get("reward_category"))}
    if rewards == {"positive", "negative"}:
        return "opposite_reward_signs"
    return None


def consistency_penalties(left: Mapping[str, Any], right: Mapping[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    factor = 1.0
    penalties: list[dict[str, Any]] = []

    def apply(name: str, multiplier: float, explanation: str) -> None:
        nonlocal factor
        factor *= multiplier
        penalties.append({"name": name, "multiplier": multiplier, "reason": explanation})

    if bool(left.get("goal_visible")) != bool(right.get("goal_visible")):
        apply("goal_visibility_mismatch", 0.78, "Only one window observes the goal.")

    progress_left = normalized_text(left.get("goal_progress", "unknown"))
    progress_right = normalized_text(right.get("goal_progress", "unknown"))
    if {progress_left, progress_right} == {"closer", "farther"}:
        apply("opposite_goal_progress", 0.55, "The windows move the agent in opposite goal directions.")
    elif progress_left != progress_right and "unknown" not in {progress_left, progress_right}:
        apply("different_goal_progress", 0.82, "The goal-progress categories differ.")

    if bool(left.get("has_reorientation")) != bool(right.get("has_reorientation")):
        apply("reorientation_mismatch", 0.72, "Only one window includes a reorientation phase.")

    skeleton_similarity = sequence_similarity(
        left.get("compressed_abstract_actions", []), right.get("compressed_abstract_actions", [])
    )
    if skeleton_similarity < 0.50:
        apply("different_action_skeleton", 0.70, "The compressed action phases differ substantially.")

    return clamp01(factor), penalties


def explain_pair(
    left: Mapping[str, Any], right: Mapping[str, Any], component_details: Mapping[str, Mapping[str, float]]
) -> tuple[list[str], list[str]]:
    agreements: list[str] = []
    disagreements: list[str] = []

    if left.get("compressed_abstract_actions") == right.get("compressed_abstract_actions"):
        agreements.append("identical compressed action skeleton")
    elif component_details["action_structure"]["compressed_sequence"] >= 0.75:
        agreements.append("similar compressed action skeleton")
    else:
        disagreements.append("different compressed action skeleton")

    if bool(left.get("goal_visible")) == bool(right.get("goal_visible")):
        agreements.append("matching goal-visibility status")
    else:
        disagreements.append("goal visible in only one window")

    if normalized_text(left.get("goal_progress")) == normalized_text(right.get("goal_progress")):
        agreements.append(f"matching goal progress: {normalized_text(left.get('goal_progress'))}")
    else:
        disagreements.append(
            f"different goal progress: {normalized_text(left.get('goal_progress'))} vs "
            f"{normalized_text(right.get('goal_progress'))}"
        )

    if component_details["semantic_context"]["events"] >= 0.75:
        agreements.append("strong overlap in semantic event labels")
    elif component_details["semantic_context"]["events"] < 0.40:
        disagreements.append("weak overlap in semantic event labels")

    if normalized_terminal(left) == normalized_terminal(right):
        agreements.append(f"matching terminal outcome: {normalized_terminal(left)}")
    else:
        disagreements.append("different terminal outcomes")

    if component_details["critic"].get("max_abs_td_error", 0.5) >= 0.75:
        agreements.append("similar critic-surprise magnitude")
    elif component_details["critic"].get("max_abs_td_error", 0.5) < 0.35:
        disagreements.append("different critic-surprise magnitude")

    return agreements, disagreements


def rank_lookup(payload: Mapping[str, Any]) -> dict[tuple[str, str], int]:
    lookup: dict[tuple[str, str], int] = {}
    for source, neighbors in payload.get("neighbors_by_window", {}).items():
        if not isinstance(neighbors, Sequence):
            continue
        for item in neighbors:
            if isinstance(item, Mapping):
                target = str(item.get("candidate_window_id"))
                lookup[(str(source), target)] = safe_int(item.get("rank"), 0)
    return lookup


def percentile(sorted_values: Sequence[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * p
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    fraction = position - low
    return sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction


def distribution(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {key: 0.0 for key in ("minimum", "q1", "median", "q3", "maximum", "mean", "std")}
    return {
        "minimum": round(ordered[0], 6),
        "q1": round(percentile(ordered, 0.25), 6),
        "median": round(percentile(ordered, 0.50), 6),
        "q3": round(percentile(ordered, 0.75), 6),
        "maximum": round(ordered[-1], 6),
        "mean": round(statistics.fmean(ordered), 6),
        "std": round(statistics.pstdev(ordered), 6),
    }


def main() -> None:
    args = parse_args()
    if not 0 < args.non_mutual_factor <= 1:
        raise ValueError("--non-mutual-factor must be in (0, 1]")

    source = Path(args.input)
    payload = json.loads(source.read_text(encoding="utf-8"))
    nodes = payload.get("compact_windows")
    pairs = payload.get("candidate_pairs")
    if not isinstance(nodes, Mapping) or not isinstance(pairs, Sequence):
        raise ValueError("Input must contain compact_windows and candidate_pairs")

    weights = normalized_weights(args.weights)
    event_weights = build_idf_weights(nodes, "semantic_events")
    signal_weights = build_idf_weights(nodes, "boundary_signal_names")
    scales = critic_scales(nodes)
    ranks = rank_lookup(payload)

    edges: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    seen_pairs: set[tuple[str, str]] = set()

    for pair in pairs:
        if not isinstance(pair, Mapping):
            skipped["malformed_pair"] += 1
            continue
        source_id = str(pair.get("window_a"))
        target_id = str(pair.get("window_b"))
        canonical = tuple(sorted((source_id, target_id)))
        if source_id == target_id or canonical in seen_pairs:
            skipped["duplicate_or_self_pair"] += 1
            continue
        seen_pairs.add(canonical)

        if source_id not in nodes or target_id not in nodes:
            skipped["missing_window"] += 1
            continue
        mutual = bool(pair.get("mutual_top_q"))
        if not mutual and not args.include_non_mutual:
            skipped["non_mutual_excluded"] += 1
            continue

        left = nodes[source_id]
        right = nodes[target_id]
        incompatibility = compatibility_reason(left, right)
        if incompatibility:
            skipped[incompatibility] += 1
            continue

        action, action_details = action_score(left, right)
        goal, goal_details = goal_score(left, right)
        semantic, semantic_details = semantic_score(left, right, event_weights, signal_weights)
        outcome, outcome_details = outcome_score(left, right)
        temporal, temporal_details = temporal_score(left, right)
        critic, critic_details = critic_score(left, right, scales, args.include_terminal_critic)

        component_scores = {
            "action_structure": action,
            "goal_context": goal,
            "semantic_context": semantic,
            "outcome": outcome,
            "temporal_shape": temporal,
            "critic": critic,
        }
        component_details = {
            "action_structure": action_details,
            "goal_context": goal_details,
            "semantic_context": semantic_details,
            "outcome": outcome_details,
            "temporal_shape": temporal_details,
            "critic": critic_details,
        }

        base = sum(weights[name] * component_scores[name] for name in weights)
        consistency_factor, penalties = consistency_penalties(left, right)
        mutual_factor = 1.0 if mutual else args.non_mutual_factor
        weight = clamp01(base * consistency_factor * mutual_factor)
        agreements, disagreements = explain_pair(left, right, component_details)

        edges.append(
            {
                "source": source_id,
                "target": target_id,
                "source_episode": str(left.get("episode_id")),
                "target_episode": str(right.get("episode_id")),
                "weight": round(weight, 6),
                "base_structured_score": round(base, 6),
                "consistency_factor": round(consistency_factor, 6),
                "mutual_factor": round(mutual_factor, 6),
                "mutual_top_q": mutual,
                "retrieval": {
                    "preliminary_similarity": round(safe_float(pair.get("preliminary_similarity")), 6),
                    "rank_source_to_target": ranks.get((source_id, target_id)),
                    "rank_target_to_source": ranks.get((target_id, source_id)),
                },
                "component_scores": {name: round(value, 6) for name, value in component_scores.items()},
                "component_details": {
                    group: {name: round(value, 6) for name, value in details.items()}
                    for group, details in component_details.items()
                },
                "penalties": penalties,
                "agreements": agreements,
                "disagreements": disagreements,
            }
        )

    edges.sort(key=lambda item: (-item["weight"], item["source"], item["target"]))
    weights_values = [safe_float(edge["weight"]) for edge in edges]

    output = {
        "schema_version": "1.0",
        "source_candidate_pairs": str(source),
        "configuration": {
            "mutual_pairs_only": not args.include_non_mutual,
            "non_mutual_factor": args.non_mutual_factor,
            "include_terminal_critic": args.include_terminal_critic,
            "component_weights": weights,
            "formula": "edge_weight = weighted_structured_score * consistency_factor * mutual_factor",
            "important_note": (
                "No final graph threshold is applied here. Behavior hints and deterministic text descriptions "
                "are excluded from the edge weight. Critic similarity has low weight and terminal reset "
                "artifacts are excluded by default."
            ),
        },
        "statistics": {
            "nodes": len(nodes),
            "input_candidate_pairs": len(pairs),
            "weighted_edges": len(edges),
            "skipped_pairs": dict(sorted(skipped.items())),
            "edge_weight_distribution": distribution(weights_values),
        },
        "nodes": nodes,
        "edges": edges,
    }

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(edges)} weighted edges for {len(nodes)} nodes to {destination}")
    print(json.dumps(output["statistics"], indent=2))


if __name__ == "__main__":
    main()
