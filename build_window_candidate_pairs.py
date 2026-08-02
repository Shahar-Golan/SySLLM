#!/usr/bin/env python3
"""Build deterministic cross-episode candidate window pairs.

The script reads the JSON produced by ``minigrid_candidate_windowing.py`` and:

1. Creates a compact, deterministic feature representation for every window.
2. Applies hard compatibility filters before any similarity calculation.
3. Scores compatible cross-episode pairs using action, semantic, text,
   outcome, and low-weight critic similarities.
4. Keeps the top-q candidates for every window.
5. Marks mutual top-q relationships, which are useful high-precision inputs
   for a later LLM edge classifier.

The script deliberately does *not* create graph edges. Its output is a
candidate-retrieval file that should be inspected before introducing an LLM.

Only Python's standard library is required.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


DEFAULT_WEIGHTS = {
    "action": 0.35,
    "semantic": 0.30,
    "text": 0.20,
    "outcome": 0.10,
    "critic": 0.05,
}

INTERACTION_ACTIONS = {"pickup", "drop", "toggle", "done"}
TURN_ACTIONS = {"turn left", "turn right"}
TERMINAL_NONE = {"", "none", "nonterminal", "not_terminal", "unknown"}

TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class WindowRecord:
    """Normalized representation of one candidate window."""

    window_id: str
    episode_id: str
    start_step: int
    end_step: int
    raw: Mapping[str, Any]
    compact: Mapping[str, Any]


@dataclass(frozen=True)
class PairScore:
    source: str
    target: str
    source_episode: str
    target_episode: str
    total: float
    breakdown: Mapping[str, float]
    compatibility_notes: Sequence[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read candidate_windows.json and retrieve the top deterministic "
            "cross-episode candidate matches for every window."
        )
    )
    parser.add_argument("--input", required=True, help="Path to candidate_windows.json")
    parser.add_argument("--output", required=True, help="Path for candidate_pairs.json")
    parser.add_argument(
        "--top-q",
        type=int,
        default=5,
        help="Maximum candidates retained for each window (default: 5)",
    )
    parser.add_argument(
        "--min-similarity",
        type=float,
        default=0.35,
        help="Minimum preliminary similarity retained in per-window results (default: 0.35)",
    )
    parser.add_argument(
        "--mutual-only",
        action="store_true",
        help="Output only pairs that are in each other's top-q lists",
    )
    parser.add_argument(
        "--allow-same-episode",
        action="store_true",
        help="Allow retrieval between windows from the same episode",
    )
    parser.add_argument(
        "--direction-sensitive",
        action="store_true",
        help=(
            "Treat left and right turns as different semantic action types. "
            "By default, exact and mirror-invariant action similarities are combined."
        ),
    )
    parser.add_argument(
        "--include-terminal-critic",
        action="store_true",
        help=(
            "Use raw critic net-value change for terminal windows. By default, "
            "terminal reset artifacts are excluded from critic similarity."
        ),
    )
    parser.add_argument(
        "--weights",
        nargs=5,
        type=float,
        metavar=("ACTION", "SEMANTIC", "TEXT", "OUTCOME", "CRITIC"),
        help=(
            "Optional five similarity weights. They are normalized automatically. "
            "Default: 0.35 0.30 0.20 0.10 0.05"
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


def normalize_text(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


def normalize_action(action: Any) -> str:
    text = normalize_text(action).replace("_", " ").replace("-", " ")
    aliases = {
        "forward": "move forward",
        "moveforward": "move forward",
        "left": "turn left",
        "right": "turn right",
        "turnleft": "turn left",
        "turnright": "turn right",
        "pick up": "pickup",
    }
    return aliases.get(text, text)


def abstract_action(action: str, direction_sensitive: bool) -> str:
    if not direction_sensitive and action in TURN_ACTIONS:
        return "turn"
    if action == "move forward":
        return "forward"
    if action in INTERACTION_ACTIONS:
        return f"interaction:{action}"
    return action


def run_length_encode(sequence: Sequence[str]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for action in sequence:
        if encoded and encoded[-1]["action"] == action:
            encoded[-1]["count"] += 1
        else:
            encoded.append({"action": action, "count": 1})
    return encoded


def compressed_sequence(sequence: Sequence[str]) -> list[str]:
    output: list[str] = []
    for item in sequence:
        if not output or output[-1] != item:
            output.append(item)
    return output


def normalize_terminal_outcome(value: Any) -> str:
    outcome = normalize_text(value)
    if outcome in TERMINAL_NONE:
        return "none"
    if "success" in outcome or outcome in {"win", "goal"}:
        return "success"
    if any(term in outcome for term in ("failure", "fail", "dead", "lava", "timeout")):
        return "failure"
    return outcome


def reward_category(reward_sum: float) -> str:
    if reward_sum > 1e-12:
        return "positive"
    if reward_sum < -1e-12:
        return "negative"
    return "zero"


def progress_category(value: Any) -> str:
    if value is None:
        return "unknown"
    change = safe_float(value)
    if change < -1e-12:
        return "closer"
    if change > 1e-12:
        return "farther"
    return "unchanged"


def signal_names(signals: Any) -> set[str]:
    if not isinstance(signals, Mapping):
        return set()
    return {normalize_text(key) for key in signals.keys()}


def event_set(summary: Mapping[str, Any]) -> set[str]:
    events = summary.get("events", [])
    if not isinstance(events, Sequence) or isinstance(events, (str, bytes)):
        return set()
    return {normalize_text(event) for event in events if normalize_text(event)}


def interaction_signature(actions: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({action for action in actions if action in INTERACTION_ACTIONS}))


def turn_signature(actions: Sequence[str], direction_sensitive: bool) -> tuple[str, ...]:
    values = [abstract_action(action, direction_sensitive) for action in actions if action in TURN_ACTIONS]
    return tuple(values)


def build_compact_window(
    episode_id: Any,
    window: Mapping[str, Any],
    direction_sensitive: bool,
) -> dict[str, Any]:
    actions = [normalize_action(action) for action in window.get("action_pattern", [])]
    abstract_actions = [abstract_action(action, direction_sensitive) for action in actions]

    semantic = window.get("semantic_summary") or {}
    critic = window.get("critic_summary") or {}
    signals = window.get("boundary_signals") or {}

    events = sorted(event_set(semantic))
    terminal = normalize_terminal_outcome(semantic.get("terminal_outcome"))
    reward_sum = safe_float(semantic.get("reward_sum"))
    goal_change = semantic.get("goal_distance_change")
    goal_progress = progress_category(goal_change)
    goal_bearings = sorted(
        {
            normalize_text(value)
            for value in semantic.get("goal_bearings", [])
            if normalize_text(value)
        }
    )
    obstacles = sorted(
        {
            normalize_text(value)
            for value in semantic.get("direct_obstacles", [])
            if normalize_text(value)
        }
    )

    action_hist = Counter(abstract_actions)
    action_total = max(len(abstract_actions), 1)
    action_histogram = {
        action: count / action_total for action, count in sorted(action_hist.items())
    }

    compact = {
        "window_id": str(window.get("window_id")),
        "episode_id": str(episode_id),
        "start_step": safe_int(window.get("start_step")),
        "end_step": safe_int(window.get("end_step")),
        "length": max(
            0,
            safe_int(window.get("end_step")) - safe_int(window.get("start_step")) + 1,
        ),
        "actions": actions,
        "abstract_actions": abstract_actions,
        "compressed_actions": compressed_sequence(actions),
        "compressed_abstract_actions": compressed_sequence(abstract_actions),
        "run_length_actions": run_length_encode(actions),
        "action_histogram": action_histogram,
        "turn_signature": list(turn_signature(actions, direction_sensitive)),
        "interaction_signature": list(interaction_signature(actions)),
        "has_reorientation": any(action in TURN_ACTIONS for action in actions),
        "semantic_events": events,
        "boundary_signal_names": sorted(signal_names(signals)),
        "goal_visible": bool(semantic.get("goal_visible", False)),
        "goal_progress": goal_progress,
        "goal_distance_change": None if goal_change is None else safe_float(goal_change),
        "goal_bearings": goal_bearings,
        "direct_obstacles": obstacles,
        "reward_sum": reward_sum,
        "reward_category": reward_category(reward_sum),
        "terminal_outcome": terminal,
        "is_terminal": terminal != "none",
        "behavior_hint": normalize_text(
            window.get("heuristic_behavior_hint") or window.get("proposed_behavior")
        ),
        "critic": {
            "net_value_change": safe_float(critic.get("net_value_change")),
            "mean_td_error": safe_float(critic.get("mean_td_error")),
            "max_abs_td_error": abs(safe_float(critic.get("max_abs_td_error"))),
            "surprising_steps": [
                safe_int(value)
                for value in critic.get("surprising_steps", [])
                if safe_int(value) > 0
            ],
        },
    }
    compact["deterministic_description"] = deterministic_description(compact)
    return compact


def deterministic_description(compact: Mapping[str, Any]) -> str:
    """Build compact text used by deterministic TF-IDF retrieval."""

    phrases: list[str] = []
    # Deliberately exclude ``behavior_hint`` from retrieval. It is a provisional
    # heuristic label and may be inaccurate; using it here would make the
    # similarity score partially circular.
    compressed = compact.get("compressed_abstract_actions", [])
    if compressed:
        phrases.append("actions " + " then ".join(str(item) for item in compressed))

    events = compact.get("semantic_events", [])
    if events:
        phrases.append("events " + " ".join(str(item) for item in events))

    phrases.append(f"goal {compact.get('goal_progress', 'unknown')}")
    phrases.append("goal visible" if compact.get("goal_visible") else "goal not visible")

    bearings = compact.get("goal_bearings", [])
    if bearings:
        phrases.append("goal bearing " + " ".join(str(item) for item in bearings))

    if compact.get("has_reorientation"):
        phrases.append("reorientation")

    interaction = compact.get("interaction_signature", [])
    if interaction:
        phrases.append("interaction " + " ".join(str(item) for item in interaction))

    terminal = compact.get("terminal_outcome", "none")
    phrases.append(f"terminal {terminal}")
    phrases.append(f"reward {compact.get('reward_category', 'zero')}")

    return ". ".join(phrases)


def flatten_windows(
    payload: Mapping[str, Any],
    direction_sensitive: bool,
) -> list[WindowRecord]:
    records: list[WindowRecord] = []
    seen_ids: set[str] = set()
    for episode in payload.get("episodes", []):
        episode_id = episode.get("episode_id")
        for window in episode.get("candidate_windows", []):
            compact = build_compact_window(episode_id, window, direction_sensitive)
            window_id = compact["window_id"]
            if not window_id or window_id == "None":
                raise ValueError(f"Window without a valid window_id in episode {episode_id!r}")
            if window_id in seen_ids:
                raise ValueError(f"Duplicate window_id: {window_id}")
            seen_ids.add(window_id)
            records.append(
                WindowRecord(
                    window_id=window_id,
                    episode_id=str(episode_id),
                    start_step=compact["start_step"],
                    end_step=compact["end_step"],
                    raw=window,
                    compact=compact,
                )
            )
    return records


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(normalize_text(text))


def build_tfidf_vectors(
    records: Sequence[WindowRecord],
) -> dict[str, dict[str, float]]:
    documents: dict[str, list[str]] = {
        record.window_id: tokenize(record.compact["deterministic_description"])
        for record in records
    }
    document_frequency: Counter[str] = Counter()
    for tokens in documents.values():
        document_frequency.update(set(tokens))

    n_docs = max(len(documents), 1)
    vectors: dict[str, dict[str, float]] = {}
    for window_id, tokens in documents.items():
        counts = Counter(tokens)
        total = max(sum(counts.values()), 1)
        vector: dict[str, float] = {}
        for token, count in counts.items():
            tf = count / total
            idf = math.log((1 + n_docs) / (1 + document_frequency[token])) + 1.0
            vector[token] = tf * idf
        vectors[window_id] = vector
    return vectors


def cosine_sparse(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    dot = sum(value * right.get(key, 0.0) for key, value in left.items())
    left_norm = math.sqrt(sum(value * value for value in left.values()))
    right_norm = math.sqrt(sum(value * value for value in right.values()))
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


def cosine_dense_dict(left: Mapping[str, float], right: Mapping[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 1.0
    dot = sum(left.get(key, 0.0) * right.get(key, 0.0) for key in keys)
    left_norm = math.sqrt(sum(left.get(key, 0.0) ** 2 for key in keys))
    right_norm = math.sqrt(sum(right.get(key, 0.0) ** 2 for key in keys))
    if left_norm <= 0 and right_norm <= 0:
        return 1.0
    if left_norm <= 0 or right_norm <= 0:
        return 0.0
    return max(0.0, min(1.0, dot / (left_norm * right_norm)))


def jaccard(left: Iterable[str], right: Iterable[str], empty_score: float = 1.0) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return empty_score
    union = a | b
    if not union:
        return empty_score
    return len(a & b) / len(union)


def sequence_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    return SequenceMatcher(None, list(left), list(right), autojunk=False).ratio()


def exact_match(left: Any, right: Any, unknown_values: set[str] | None = None) -> float:
    if unknown_values and str(left) in unknown_values and str(right) in unknown_values:
        return 1.0
    return 1.0 if left == right else 0.0


def robust_scale(values: Sequence[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 1.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    median = (
        ordered[mid]
        if len(ordered) % 2 == 1
        else (ordered[mid - 1] + ordered[mid]) / 2
    )
    deviations = sorted(abs(value - median) for value in ordered)
    dmid = len(deviations) // 2
    mad = (
        deviations[dmid]
        if len(deviations) % 2 == 1
        else (deviations[dmid - 1] + deviations[dmid]) / 2
    )
    return median, max(mad * 1.4826, 1e-6)


def hard_compatibility(
    left: WindowRecord,
    right: WindowRecord,
    allow_same_episode: bool,
) -> tuple[bool, list[str], str | None]:
    a, b = left.compact, right.compact
    notes: list[str] = []

    if not allow_same_episode and left.episode_id == right.episode_id:
        return False, notes, "same_episode_excluded"

    terminal_a = a["terminal_outcome"]
    terminal_b = b["terminal_outcome"]
    if a["is_terminal"] != b["is_terminal"]:
        return False, notes, "terminal_vs_nonterminal"
    if a["is_terminal"] and terminal_a != terminal_b:
        return False, notes, "incompatible_terminal_outcomes"
    if a["is_terminal"]:
        notes.append(f"both terminal: {terminal_a}")

    interaction_a = tuple(a["interaction_signature"])
    interaction_b = tuple(b["interaction_signature"])
    if bool(interaction_a) != bool(interaction_b):
        return False, notes, "interaction_vs_noninteraction"
    if interaction_a and interaction_a != interaction_b:
        return False, notes, "different_interaction_types"
    if interaction_a:
        notes.append("matching interaction signature")

    reward_a = a["reward_category"]
    reward_b = b["reward_category"]
    if reward_a != reward_b and {reward_a, reward_b} == {"positive", "negative"}:
        return False, notes, "opposite_reward_signs"

    return True, notes, None


def action_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    histogram = cosine_dense_dict(left["action_histogram"], right["action_histogram"])
    compressed = sequence_similarity(
        left["compressed_abstract_actions"], right["compressed_abstract_actions"]
    )
    full_sequence = sequence_similarity(left["abstract_actions"], right["abstract_actions"])
    length_ratio = min(left["length"], right["length"]) / max(left["length"], right["length"], 1)
    reorientation = exact_match(left["has_reorientation"], right["has_reorientation"])
    return (
        0.35 * histogram
        + 0.30 * compressed
        + 0.20 * full_sequence
        + 0.10 * length_ratio
        + 0.05 * reorientation
    )


def semantic_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    events = jaccard(left["semantic_events"], right["semantic_events"], empty_score=0.5)
    goal_visible = exact_match(left["goal_visible"], right["goal_visible"])
    goal_progress = exact_match(
        left["goal_progress"], right["goal_progress"], unknown_values={"unknown"}
    )
    bearings = jaccard(left["goal_bearings"], right["goal_bearings"], empty_score=0.5)
    signals = jaccard(
        left["boundary_signal_names"], right["boundary_signal_names"], empty_score=0.5
    )
    obstacles = jaccard(left["direct_obstacles"], right["direct_obstacles"], empty_score=0.5)
    return (
        0.35 * events
        + 0.20 * goal_visible
        + 0.20 * goal_progress
        + 0.10 * bearings
        + 0.10 * signals
        + 0.05 * obstacles
    )


def outcome_similarity(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    terminal = exact_match(left["terminal_outcome"], right["terminal_outcome"])
    reward = exact_match(left["reward_category"], right["reward_category"])
    progress = exact_match(
        left["goal_progress"], right["goal_progress"], unknown_values={"unknown"}
    )
    return 0.50 * terminal + 0.25 * reward + 0.25 * progress


def critic_similarity(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
    critic_scales: Mapping[str, tuple[float, float]],
    include_terminal_critic: bool,
) -> float:
    # Terminal value drops mostly reflect V(terminal)=0. Exclude net value change
    # unless the user explicitly requests otherwise.
    features = ["max_abs_td_error", "mean_td_error"]
    if include_terminal_critic or not (left["is_terminal"] or right["is_terminal"]):
        features.append("net_value_change")

    scores: list[float] = []
    for feature in features:
        _, scale = critic_scales[feature]
        a = safe_float(left["critic"].get(feature))
        b = safe_float(right["critic"].get(feature))
        scores.append(math.exp(-abs(a - b) / scale))
    return sum(scores) / len(scores) if scores else 0.5


def normalized_weights(raw: Sequence[float] | None) -> dict[str, float]:
    if raw is None:
        return dict(DEFAULT_WEIGHTS)
    if len(raw) != 5:
        raise ValueError("Exactly five weights are required")
    if any(value < 0 for value in raw):
        raise ValueError("Similarity weights cannot be negative")
    total = sum(raw)
    if total <= 0:
        raise ValueError("At least one similarity weight must be positive")
    names = ["action", "semantic", "text", "outcome", "critic"]
    return {name: value / total for name, value in zip(names, raw)}


def score_pair(
    left: WindowRecord,
    right: WindowRecord,
    tfidf: Mapping[str, Mapping[str, float]],
    critic_scales: Mapping[str, tuple[float, float]],
    weights: Mapping[str, float],
    include_terminal_critic: bool,
    compatibility_notes: Sequence[str],
) -> PairScore:
    a, b = left.compact, right.compact
    breakdown = {
        "action": action_similarity(a, b),
        "semantic": semantic_similarity(a, b),
        "text": cosine_sparse(tfidf[left.window_id], tfidf[right.window_id]),
        "outcome": outcome_similarity(a, b),
        "critic": critic_similarity(
            a, b, critic_scales, include_terminal_critic=include_terminal_critic
        ),
    }
    total = sum(weights[name] * breakdown[name] for name in weights)
    return PairScore(
        source=left.window_id,
        target=right.window_id,
        source_episode=left.episode_id,
        target_episode=right.episode_id,
        total=max(0.0, min(1.0, total)),
        breakdown=breakdown,
        compatibility_notes=list(compatibility_notes),
    )


def rounded(value: float) -> float:
    return round(float(value), 6)


def pair_key(left: str, right: str) -> tuple[str, str]:
    return tuple(sorted((left, right)))


def main() -> None:
    args = parse_args()
    if args.top_q < 1:
        raise ValueError("--top-q must be at least 1")
    if not 0 <= args.min_similarity <= 1:
        raise ValueError("--min-similarity must be between 0 and 1")

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()

    with input_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    records = flatten_windows(payload, direction_sensitive=args.direction_sensitive)
    record_by_id = {record.window_id: record for record in records}
    if len(records) < 2:
        raise ValueError("At least two candidate windows are required")

    weights = normalized_weights(args.weights)
    tfidf = build_tfidf_vectors(records)

    critic_values = {
        feature: [safe_float(record.compact["critic"].get(feature)) for record in records]
        for feature in ("net_value_change", "mean_td_error", "max_abs_td_error")
    }
    critic_scales = {feature: robust_scale(values) for feature, values in critic_values.items()}

    scored_by_window: dict[str, list[PairScore]] = defaultdict(list)
    filter_counts: Counter[str] = Counter()
    compatible_pair_count = 0

    for index, left in enumerate(records):
        for right in records[index + 1 :]:
            compatible, notes, rejection = hard_compatibility(
                left, right, allow_same_episode=args.allow_same_episode
            )
            if not compatible:
                filter_counts[rejection or "unknown"] += 1
                continue
            compatible_pair_count += 1
            score = score_pair(
                left,
                right,
                tfidf=tfidf,
                critic_scales=critic_scales,
                weights=weights,
                include_terminal_critic=args.include_terminal_critic,
                compatibility_notes=notes,
            )
            scored_by_window[left.window_id].append(score)
            reverse = PairScore(
                source=right.window_id,
                target=left.window_id,
                source_episode=right.episode_id,
                target_episode=left.episode_id,
                total=score.total,
                breakdown=score.breakdown,
                compatibility_notes=score.compatibility_notes,
            )
            scored_by_window[right.window_id].append(reverse)

    top_neighbors: dict[str, list[PairScore]] = {}
    for record in records:
        ranked = sorted(
            scored_by_window.get(record.window_id, []),
            key=lambda item: (-item.total, item.target),
        )
        top_neighbors[record.window_id] = [
            score for score in ranked if score.total >= args.min_similarity
        ][: args.top_q]

    top_sets = {
        window_id: {score.target for score in scores}
        for window_id, scores in top_neighbors.items()
    }

    neighbors_json: dict[str, list[dict[str, Any]]] = {}
    unique_pairs: dict[tuple[str, str], dict[str, Any]] = {}

    for record in records:
        entries: list[dict[str, Any]] = []
        for rank, score in enumerate(top_neighbors[record.window_id], start=1):
            mutual = record.window_id in top_sets.get(score.target, set())
            if args.mutual_only and not mutual:
                continue
            entry = {
                "rank": rank,
                "candidate_window_id": score.target,
                "candidate_episode_id": score.target_episode,
                "preliminary_similarity": rounded(score.total),
                "similarity_breakdown": {
                    key: rounded(value) for key, value in score.breakdown.items()
                },
                "mutual_top_q": mutual,
                "llm_review_priority": (
                    "high"
                    if mutual and score.total >= 0.70
                    else "medium"
                    if mutual or score.total >= 0.60
                    else "low"
                ),
                "compatibility_notes": list(score.compatibility_notes),
            }
            entries.append(entry)

            key = pair_key(record.window_id, score.target)
            existing = unique_pairs.get(key)
            pair_entry = {
                "window_a": key[0],
                "window_b": key[1],
                "episode_a": record_by_id[key[0]].episode_id,
                "episode_b": record_by_id[key[1]].episode_id,
                "preliminary_similarity": rounded(score.total),
                "similarity_breakdown": {
                    name: rounded(value) for name, value in score.breakdown.items()
                },
                "mutual_top_q": mutual,
                "llm_review_priority": entry["llm_review_priority"],
            }
            if existing is None or pair_entry["preliminary_similarity"] > existing["preliminary_similarity"]:
                unique_pairs[key] = pair_entry
            elif mutual:
                existing["mutual_top_q"] = True
                if score.total >= 0.70:
                    existing["llm_review_priority"] = "high"

        neighbors_json[record.window_id] = entries

    pair_list = sorted(
        unique_pairs.values(),
        key=lambda item: (-item["preliminary_similarity"], item["window_a"], item["window_b"]),
    )
    if args.mutual_only:
        pair_list = [pair for pair in pair_list if pair["mutual_top_q"]]

    compact_windows = {
        record.window_id: {
            key: value
            for key, value in record.compact.items()
            if key
            not in {
                "actions",  # Full actions remain available in compressed/run-length forms.
                "critic",   # Reinsert below with rounded values.
            }
        }
        for record in records
    }
    for record in records:
        compact_windows[record.window_id]["critic"] = {
            key: rounded(value) if isinstance(value, (int, float)) else value
            for key, value in record.compact["critic"].items()
        }

    output = {
        "schema_version": "1.0",
        "source_candidate_windows": str(input_path),
        "configuration": {
            "top_q": args.top_q,
            "min_similarity": args.min_similarity,
            "mutual_only": args.mutual_only,
            "allow_same_episode": args.allow_same_episode,
            "direction_sensitive": args.direction_sensitive,
            "include_terminal_critic": args.include_terminal_critic,
            "weights": {name: rounded(value) for name, value in weights.items()},
            "hard_filters": [
                "same episode excluded unless --allow-same-episode",
                "terminal windows compared only with matching terminal outcomes",
                "interaction windows compared only with matching interaction types",
                "opposite reward signs excluded",
            ],
            "note": (
                "Scores are for candidate retrieval only. They are not final graph edges "
                "or evidence that two windows express the same behavior."
            ),
        },
        "statistics": {
            "episodes": len({record.episode_id for record in records}),
            "windows": len(records),
            "all_unordered_pairs": len(records) * (len(records) - 1) // 2,
            "compatible_unordered_pairs": compatible_pair_count,
            "unique_retained_candidate_pairs": len(pair_list),
            "mutual_retained_pairs": sum(1 for pair in pair_list if pair["mutual_top_q"]),
            "hard_filter_rejections": dict(sorted(filter_counts.items())),
        },
        "compact_windows": compact_windows,
        "neighbors_by_window": neighbors_json,
        "candidate_pairs": pair_list,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(f"Read {len(records)} windows from {input_path}")
    print(f"Retained {len(pair_list)} unique candidate pairs")
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
