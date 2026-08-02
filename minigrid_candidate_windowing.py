#!/usr/bin/env python3
"""Deterministic candidate-window extraction for MiniGrid trajectory CSV files.

Expected CSV columns (case-sensitive names are preferred, but minor aliases are
accepted):
    Episode, Step, Textual Observation, Next Action, Image Filename,
    Step Reward, Cumulative Reward, Critic Value Before, Critic Value After,
    Value Change, TD Error, Discounted Return

The script does not ask an LLM to segment the episode. It proposes boundaries
from observable action/semantic changes and uses TD error only as a critic-
surprise signal. The output is a JSON object with one candidate_windows list per
input episode, plus a MiniGrid semantic dictionary that can be passed to an LLM
in a later stage.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "episode": ("Episode", "episode", "episode_id"),
    "step": ("Step", "step", "step_id"),
    "observation": ("Textual Observation", "observation", "textual_observation"),
    "action": ("Next Action", "action", "next_action"),
    "image": ("Image Filename", "image", "image_filename"),
    "step_reward": ("Step Reward", "reward", "step_reward"),
    "cumulative_reward": ("Cumulative Reward", "cumulative_reward"),
    "critic_before": ("Critic Value Before", "critic_before", "value_before"),
    "critic_after": ("Critic Value After", "critic_after", "value_after"),
    "value_change": ("Value Change", "value_change", "delta_value"),
    "td_error": ("TD Error", "td_error", "delta", "temporal_difference_error"),
    "discounted_return": ("Discounted Return", "discounted_return", "return"),
}

# Exact MiniGrid terminology can vary by wrapper. These categories are deliberately
# broad so that the JSON remains useful across multiple MiniGrid tasks.
MINIGRID_SEMANTIC_DICTIONARY: dict[str, Any] = {
    "action_semantics": {
        "move forward": "Advance one grid cell in the current orientation when the cell is traversable.",
        "turn left": "Rotate 90 degrees left without changing grid position.",
        "turn right": "Rotate 90 degrees right without changing grid position.",
        "pickup": "Pick up a portable object from the cell directly ahead when allowed.",
        "drop": "Drop the carried object into the cell directly ahead when allowed.",
        "toggle": "Interact with the object directly ahead, commonly opening or closing a door.",
        "done": "Declare completion in environments that expose an explicit done action.",
    },
    "object_semantics": {
        "goal": "Target cell; entering it commonly terminates the episode successfully.",
        "wall": "Impassable obstacle.",
        "lava": "Hazard that commonly terminates the episode negatively.",
        "door": "Potentially traversable barrier; may need toggling and sometimes a matching key.",
        "key": "Portable object that may unlock a matching door.",
        "ball": "Portable or blocking object depending on the task configuration.",
        "box": "Portable or blocking object depending on the task configuration.",
    },
    "relative_positions": {
        "front": "Directly along the agent's current orientation.",
        "front_left": "Visible ahead and to the left.",
        "front_right": "Visible ahead and to the right.",
        "left": "Lateral to the left.",
        "right": "Lateral to the right.",
    },
    "boundary_cues": {
        "turn_completed": "A turn followed by a non-turn action often closes a reorientation phase.",
        "interaction_completed": "Pickup, drop, or toggle followed by another action often closes an interaction phase.",
        "goal_became_visible": "A new goal observation can mark a change from exploration to goal-directed navigation.",
        "goal_bearing_changed": "A changed relative bearing can indicate reorientation.",
        "critic_surprise": "Large absolute TD error means the transition differed from the critic's expectation; it is not automatically a semantic boundary.",
        "reward_or_terminal": "Reward and episode termination are strong outcome boundaries.",
    },
}

ENTITY_PATTERN = re.compile(
    r"There is an?\s+"
    r"(?P<color>[A-Za-z_-]+)\s+"
    r"(?P<object>[A-Za-z_-]+)\s+"
    r"(?P<distance>\d+)\s+tiles?\s+"
    r"(?P<relation>[^.\n]+)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class Entity:
    color: str
    object_type: str
    distance: int
    relation: str


@dataclass
class StepRecord:
    episode_id: int | str
    step: int
    observation: str
    action: str
    image_filename: str
    step_reward: float
    cumulative_reward: float
    critic_before: float
    critic_after: float
    value_change: float
    td_error: float
    discounted_return: float
    entities: list[Entity] = field(default_factory=list)


@dataclass
class BoundaryCandidate:
    after_index: int
    score: float
    reasons: list[str] = field(default_factory=list)
    signals: dict[str, Any] = field(default_factory=dict)

    def add(self, score: float, reason: str, signal_name: str | None = None, value: Any = True) -> None:
        self.score += score
        if reason not in self.reasons:
            self.reasons.append(reason)
        if signal_name is not None:
            self.signals[signal_name] = value


def normalize_relation(raw: str) -> str:
    text = re.sub(r"\s+", " ", raw.strip().lower())
    mapping = {
        "in front of": "front",
        "in the front-left area": "front_left",
        "in the front-right area": "front_right",
        "to the left": "left",
        "to the right": "right",
    }
    return mapping.get(text, text.replace("-", "_").replace(" ", "_"))


def parse_observation(text: str) -> list[Entity]:
    entities: list[Entity] = []
    for match in ENTITY_PATTERN.finditer(text or ""):
        entities.append(
            Entity(
                color=match.group("color").lower(),
                object_type=match.group("object").lower(),
                distance=int(match.group("distance")),
                relation=normalize_relation(match.group("relation")),
            )
        )
    return entities


def parse_float(value: Any, *, default: float = 0.0) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        number = float(text)
    except ValueError as exc:
        raise ValueError(f"Cannot parse numeric value {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"Expected a finite numeric value, got {value!r}")
    return number


def parse_episode_id(value: Any) -> int | str:
    text = str(value).strip()
    try:
        return int(text)
    except ValueError:
        return text


def normalize_action(action: str) -> str:
    text = re.sub(r"[_-]+", " ", (action or "").strip().lower())
    return re.sub(r"\s+", " ", text)


def action_family(action: str) -> str:
    action = normalize_action(action)
    if action in {"turn left", "turn right", "left", "right"}:
        return "turn"
    if action in {"move forward", "forward", "move"}:
        return "move"
    if action in {"pickup", "pick up", "drop", "toggle", "open", "close"}:
        return "interaction"
    if action in {"done", "finish", "terminate"}:
        return "terminal"
    return "other"


def action_turn_direction(action: str) -> str | None:
    action = normalize_action(action)
    if "left" in action and action_family(action) == "turn":
        return "left"
    if "right" in action and action_family(action) == "turn":
        return "right"
    return None


def nearest_entity(
    entities: Iterable[Entity],
    object_types: set[str],
    relations: set[str] | None = None,
) -> Entity | None:
    eligible = [
        entity
        for entity in entities
        if entity.object_type in object_types
        and (relations is None or entity.relation in relations)
    ]
    return min(eligible, key=lambda entity: entity.distance, default=None)


def nearest_goal(entities: Iterable[Entity]) -> Entity | None:
    return nearest_entity(entities, {"goal"})


def direct_obstacle(entities: Iterable[Entity]) -> Entity | None:
    return nearest_entity(
        entities,
        {"wall", "lava", "door", "ball", "box"},
        {"front"},
    )


def resolve_columns(fieldnames: Sequence[str] | None) -> dict[str, str]:
    if not fieldnames:
        raise ValueError("The CSV has no header row.")

    exact = {name.strip(): name for name in fieldnames}
    folded = {name.strip().casefold(): name for name in fieldnames}
    resolved: dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        match: str | None = None
        for alias in aliases:
            if alias in exact:
                match = exact[alias]
                break
            if alias.casefold() in folded:
                match = folded[alias.casefold()]
                break
        if match is None:
            raise ValueError(
                f"Missing required column for {canonical!r}. Accepted names: {', '.join(aliases)}"
            )
        resolved[canonical] = match
    return resolved


def load_csv(path: Path) -> list[StepRecord]:
    records: list[StepRecord] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = resolve_columns(reader.fieldnames)
        for line_number, row in enumerate(reader, start=2):
            try:
                observation = str(row[columns["observation"]] or "")
                records.append(
                    StepRecord(
                        episode_id=parse_episode_id(row[columns["episode"]]),
                        step=int(parse_float(row[columns["step"]])),
                        observation=observation,
                        action=normalize_action(str(row[columns["action"]] or "")),
                        image_filename=str(row[columns["image"]] or "").strip(),
                        step_reward=parse_float(row[columns["step_reward"]]),
                        cumulative_reward=parse_float(row[columns["cumulative_reward"]]),
                        critic_before=parse_float(row[columns["critic_before"]]),
                        critic_after=parse_float(row[columns["critic_after"]]),
                        value_change=parse_float(row[columns["value_change"]]),
                        td_error=parse_float(row[columns["td_error"]]),
                        discounted_return=parse_float(row[columns["discounted_return"]]),
                        entities=parse_observation(observation),
                    )
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid CSV data on line {line_number}: {exc}") from exc

    if not records:
        raise ValueError("The CSV contains no trajectory rows.")
    return records


def median_absolute_deviation(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)


def td_outlier_threshold(
    episode: Sequence[StepRecord],
    floor: float,
    mad_multiplier: float,
) -> float:
    values = [abs(row.td_error) for row in episode[:-1] or episode]
    if not values:
        return floor
    median = statistics.median(values)
    mad = median_absolute_deviation(values)
    # 1.4826 turns MAD into a robust estimate comparable with standard deviation
    # under a normal distribution. The floor protects very flat episodes.
    robust_threshold = median + mad_multiplier * 1.4826 * mad
    return max(floor, robust_threshold)


def semantic_transition(before: StepRecord, after: StepRecord) -> dict[str, Any]:
    before_goal = nearest_goal(before.entities)
    after_goal = nearest_goal(after.entities)
    before_obstacle = direct_obstacle(before.entities)
    after_obstacle = direct_obstacle(after.entities)

    result: dict[str, Any] = {
        "goal_became_visible": before_goal is None and after_goal is not None,
        "goal_disappeared": before_goal is not None and after_goal is None,
        "goal_bearing_changed": bool(
            before_goal
            and after_goal
            and before_goal.relation != after_goal.relation
        ),
        "obstacle_became_directly_ahead": before_obstacle is None and after_obstacle is not None,
    }

    if before_goal and after_goal:
        result["goal_distance_change"] = after_goal.distance - before_goal.distance
        result["goal_bearing_before"] = before_goal.relation
        result["goal_bearing_after"] = after_goal.relation
    if after_obstacle:
        result["direct_obstacle_after"] = {
            "object": after_obstacle.object_type,
            "color": after_obstacle.color,
            "distance": after_obstacle.distance,
        }
    return result


def add_or_get_candidate(
    candidates: dict[int, BoundaryCandidate], after_index: int
) -> BoundaryCandidate:
    if after_index not in candidates:
        candidates[after_index] = BoundaryCandidate(after_index=after_index, score=0.0)
    return candidates[after_index]


def propose_raw_boundaries(
    episode: Sequence[StepRecord],
    *,
    td_threshold: float,
) -> dict[int, BoundaryCandidate]:
    candidates: dict[int, BoundaryCandidate] = {}

    for index in range(len(episode) - 1):
        current = episode[index]
        nxt = episode[index + 1]
        current_family = action_family(current.action)
        next_family = action_family(nxt.action)
        transition = semantic_transition(current, nxt)
        candidate = add_or_get_candidate(candidates, index)

        # A turn belongs to the phase that motivated the turn. Once the next
        # action resumes movement/interaction, close the current window after
        # the turn. This gives patterns such as move × N -> turn.
        if current_family == "turn" and next_family != "turn":
            direction = action_turn_direction(current.action) or "directional"
            candidate.add(
                4.0,
                f"{direction} turn completed before the next action phase",
                "turn_completed",
                current.action,
            )

        if current_family == "interaction" and next_family != "interaction":
            candidate.add(
                4.0,
                f"interaction action '{current.action}' completed",
                "interaction_completed",
                current.action,
            )

        if transition["goal_became_visible"]:
            candidate.add(
                2.5,
                "the goal became visible in the next observation",
                "goal_became_visible",
            )

        if transition["goal_bearing_changed"]:
            candidate.add(
                1.25,
                "the goal's relative bearing changed",
                "goal_bearing_change",
                {
                    "before": transition.get("goal_bearing_before"),
                    "after": transition.get("goal_bearing_after"),
                },
            )

        if transition["obstacle_became_directly_ahead"]:
            candidate.add(
                0.75,
                "an obstacle became directly ahead",
                "obstacle_became_directly_ahead",
                transition.get("direct_obstacle_after"),
            )

        if abs(current.td_error) >= td_threshold:
            candidate.add(
                1.5,
                "absolute TD error exceeded the episode's robust surprise threshold",
                "critic_surprise",
                {
                    "abs_td_error": abs(current.td_error),
                    "threshold": td_threshold,
                },
            )

        if current.step_reward != 0.0:
            candidate.add(
                5.0,
                "a non-zero reward was observed",
                "nonzero_reward",
                current.step_reward,
            )

        # Delete empty candidates created only for convenient accumulation.
        if candidate.score == 0.0:
            candidates.pop(index, None)

    # The last step always closes the episode. Treat a positive terminal reward
    # as successful completion; do not infer success from critic sign.
    final_index = len(episode) - 1
    final = add_or_get_candidate(candidates, final_index)
    final.add(10.0, "episode ended", "episode_end", True)
    if episode[-1].step_reward > 0:
        final.add(
            5.0,
            "the final transition received a positive reward",
            "terminal_success",
            episode[-1].step_reward,
        )
    elif episode[-1].step_reward < 0:
        final.add(
            5.0,
            "the final transition received a negative reward",
            "terminal_failure",
            episode[-1].step_reward,
        )

    return candidates


def merge_nearby_candidates(
    candidates: dict[int, BoundaryCandidate],
    *,
    radius: int,
    final_index: int,
) -> list[BoundaryCandidate]:
    non_final = sorted(
        (candidate for index, candidate in candidates.items() if index != final_index),
        key=lambda item: item.after_index,
    )
    groups: list[list[BoundaryCandidate]] = []
    for candidate in non_final:
        if not groups or candidate.after_index - groups[-1][-1].after_index > radius:
            groups.append([candidate])
        else:
            groups[-1].append(candidate)

    merged: list[BoundaryCandidate] = []
    for group in groups:
        # Prefer the strongest candidate. On equal score, prefer the later point,
        # which tends to include the completing turn/interaction in its window.
        chosen = max(group, key=lambda item: (item.score, item.after_index))
        all_reasons: list[str] = []
        all_signals: dict[str, Any] = {}
        for member in group:
            for reason in member.reasons:
                if reason not in all_reasons:
                    all_reasons.append(reason)
            for key, value in member.signals.items():
                if key not in all_signals:
                    all_signals[key] = value
                elif all_signals[key] != value:
                    existing = all_signals[key]
                    if not isinstance(existing, list):
                        existing = [existing]
                    if value not in existing:
                        existing.append(value)
                    all_signals[key] = existing

        merged.append(
            BoundaryCandidate(
                after_index=chosen.after_index,
                score=sum(member.score for member in group),
                reasons=all_reasons,
                signals=all_signals,
            )
        )

    merged.append(candidates[final_index])
    return sorted(merged, key=lambda item: item.after_index)


def enforce_window_constraints(
    merged: Sequence[BoundaryCandidate],
    raw_candidates: dict[int, BoundaryCandidate],
    *,
    number_of_steps: int,
    min_window_steps: int,
    max_window_steps: int,
) -> list[BoundaryCandidate]:
    final_index = number_of_steps - 1
    selected: list[BoundaryCandidate] = []
    start_index = 0

    for candidate in merged:
        if candidate.after_index == final_index:
            continue
        length = candidate.after_index - start_index + 1
        remaining = final_index - candidate.after_index
        if length < min_window_steps:
            continue
        if remaining < min_window_steps:
            # Avoid a one-step tail; the late event remains visible in the final
            # window's action/state details.
            continue
        selected.append(candidate)
        start_index = candidate.after_index + 1

    # Deterministic fallback: prevent extremely long windows. Prefer a raw
    # candidate within range; otherwise split at max_window_steps.
    constrained: list[BoundaryCandidate] = []
    start_index = 0
    all_boundaries = selected + [raw_candidates[final_index]]
    for natural_boundary in all_boundaries:
        while natural_boundary.after_index - start_index + 1 > max_window_steps:
            earliest = start_index + min_window_steps - 1
            latest = start_index + max_window_steps - 1
            possible = [
                candidate
                for index, candidate in raw_candidates.items()
                if earliest <= index <= latest and index < natural_boundary.after_index
            ]
            if possible:
                fallback = max(possible, key=lambda item: (item.score, item.after_index))
            else:
                fallback = BoundaryCandidate(
                    after_index=latest,
                    score=0.0,
                    reasons=[f"maximum window length of {max_window_steps} steps reached"],
                    signals={"max_window_fallback": True},
                )
            if constrained and fallback.after_index <= constrained[-1].after_index:
                break
            constrained.append(fallback)
            start_index = fallback.after_index + 1
        if not constrained or natural_boundary.after_index > constrained[-1].after_index:
            constrained.append(natural_boundary)
            start_index = natural_boundary.after_index + 1

    # Last safety check: merge a short final window into its predecessor.
    if len(constrained) >= 2:
        previous_end = constrained[-2].after_index
        final_length = final_index - previous_end
        if final_length < min_window_steps:
            constrained.pop(-2)

    return constrained


def ordered_unique(items: Iterable[str]) -> list[str]:
    result: list[str] = []
    for item in items:
        if item and item not in result:
            result.append(item)
    return result


def infer_behavior_label(window: Sequence[StepRecord]) -> str:
    actions = [row.action for row in window]
    move_count = sum(action_family(action) == "move" for action in actions)
    turns = [direction for action in actions if (direction := action_turn_direction(action))]
    last_turn = turns[-1] if turns else None

    goals = [nearest_goal(row.entities) for row in window]
    visible_goals = [goal for goal in goals if goal is not None]
    start_goal = next((goal for goal in goals if goal is not None), None)
    end_goal = next((goal for goal in reversed(goals) if goal is not None), None)
    goal_closer = bool(start_goal and end_goal and end_goal.distance < start_goal.distance)
    direct_obstacle_seen = any(direct_obstacle(row.entities) is not None for row in window)
    terminal_success = window[-1].step_reward > 0
    terminal_failure = window[-1].step_reward < 0

    if terminal_success:
        return "final goal alignment and successful goal entry"
    if terminal_failure:
        return "terminal transition with negative outcome"
    if visible_goals:
        if goal_closer and last_turn and direct_obstacle_seen:
            return "goal approach with obstacle-aware reorientation"
        if goal_closer and last_turn:
            return f"goal approach followed by {last_turn} reorientation"
        if goal_closer and move_count:
            return "goal-directed forward navigation"
        if last_turn:
            return f"reorientation while the goal is visible ({last_turn})"
        return "navigation while the goal is visible"
    if move_count and last_turn:
        return f"initial navigation followed by {last_turn} reorientation"
    if move_count:
        return "forward exploration"
    if last_turn:
        return f"in-place {last_turn} reorientation"
    return "local navigation or interaction"


def summarize_window(
    window: Sequence[StepRecord],
    boundary: BoundaryCandidate,
    *,
    td_threshold: float,
) -> dict[str, Any]:
    td_values = [row.td_error for row in window]
    value_changes = [row.value_change for row in window]
    goals = [nearest_goal(row.entities) for row in window]
    visible_goals = [goal for goal in goals if goal is not None]
    direct_obstacles = ordered_unique(
        f"{obstacle.color} {obstacle.object_type}"
        for row in window
        if (obstacle := direct_obstacle(row.entities)) is not None
    )

    start_goal = next((goal for goal in goals if goal is not None), None)
    end_goal = next((goal for goal in reversed(goals) if goal is not None), None)
    if start_goal and end_goal:
        goal_distance_change: int | None = end_goal.distance - start_goal.distance
    else:
        goal_distance_change = None

    reward_sum = sum(row.step_reward for row in window)
    terminal_outcome = (
        "success"
        if window[-1].step_reward > 0
        else "failure"
        if window[-1].step_reward < 0
        else "none"
    )

    semantic_events: list[str] = []
    if visible_goals:
        semantic_events.append("goal visible")
    if goal_distance_change is not None:
        if goal_distance_change < 0:
            semantic_events.append("goal became closer")
        elif goal_distance_change > 0:
            semantic_events.append("goal became farther")
    if direct_obstacles:
        semantic_events.append("obstacle observed directly ahead")
    if any(action_family(row.action) == "turn" for row in window):
        semantic_events.append("reorientation action")
    if reward_sum != 0:
        semantic_events.append("non-zero reward")
    if terminal_outcome != "none":
        semantic_events.append(f"terminal {terminal_outcome}")

    return {
        "window_id": f"ep{window[0].episode_id}_steps_{window[0].step}_{window[-1].step}",
        "start_step": window[0].step,
        "end_step": window[-1].step,
        "image_filenames": [row.image_filename for row in window if row.image_filename],
        "action_pattern": [row.action for row in window],
        "proposed_behavior": infer_behavior_label(window),
        "boundary_reasons": boundary.reasons,
        "boundary_score": round(boundary.score, 6),
        "boundary_signals": boundary.signals,
        "semantic_summary": {
            "events": semantic_events,
            "goal_visible": bool(visible_goals),
            "goal_start_distance": start_goal.distance if start_goal else None,
            "goal_end_distance": end_goal.distance if end_goal else None,
            "goal_distance_change": goal_distance_change,
            "goal_bearings": ordered_unique(goal.relation for goal in visible_goals),
            "direct_obstacles": direct_obstacles,
            "reward_sum": round(reward_sum, 9),
            "terminal_outcome": terminal_outcome,
        },
        "critic_summary": {
            "critic_value_start": round(window[0].critic_before, 9),
            "critic_value_end": round(window[-1].critic_after, 9),
            "net_value_change": round(window[-1].critic_after - window[0].critic_before, 9),
            "mean_value_change": round(statistics.fmean(value_changes), 9),
            "mean_td_error": round(statistics.fmean(td_values), 9),
            "max_abs_td_error": round(max(abs(value) for value in td_values), 9),
            "td_surprise_threshold": round(td_threshold, 9),
            "surprising_steps": [
                row.step for row in window if abs(row.td_error) >= td_threshold
            ],
        },
        "textual_observations": [
            {"step": row.step, "text": row.observation} for row in window
        ],
    }


def segment_episode(
    episode: Sequence[StepRecord],
    *,
    min_window_steps: int,
    max_window_steps: int,
    td_floor: float,
    td_mad_multiplier: float,
    boundary_merge_radius: int,
) -> dict[str, Any]:
    if not episode:
        raise ValueError("Cannot segment an empty episode.")
    episode = sorted(episode, key=lambda row: row.step)

    td_threshold = td_outlier_threshold(
        episode,
        floor=td_floor,
        mad_multiplier=td_mad_multiplier,
    )
    raw = propose_raw_boundaries(episode, td_threshold=td_threshold)
    merged = merge_nearby_candidates(
        raw,
        radius=boundary_merge_radius,
        final_index=len(episode) - 1,
    )
    boundaries = enforce_window_constraints(
        merged,
        raw,
        number_of_steps=len(episode),
        min_window_steps=min_window_steps,
        max_window_steps=max_window_steps,
    )

    windows: list[dict[str, Any]] = []
    start_index = 0
    for boundary in boundaries:
        end_index = boundary.after_index
        windows.append(
            summarize_window(
                episode[start_index : end_index + 1],
                boundary,
                td_threshold=td_threshold,
            )
        )
        start_index = end_index + 1

    return {
        "episode_id": episode[0].episode_id,
        "number_of_steps": len(episode),
        "td_surprise_threshold": round(td_threshold, 9),
        "candidate_windows": windows,
    }


def group_by_episode(records: Sequence[StepRecord]) -> list[list[StepRecord]]:
    grouped: dict[int | str, list[StepRecord]] = {}
    episode_order: list[int | str] = []
    for record in records:
        if record.episode_id not in grouped:
            grouped[record.episode_id] = []
            episode_order.append(record.episode_id)
        grouped[record.episode_id].append(record)
    return [grouped[episode_id] for episode_id in episode_order]


def build_output(
    records: Sequence[StepRecord],
    *,
    input_path: Path,
    min_window_steps: int,
    max_window_steps: int,
    td_floor: float,
    td_mad_multiplier: float,
    boundary_merge_radius: int,
    include_dictionary: bool,
) -> dict[str, Any]:
    episodes = [
        segment_episode(
            episode,
            min_window_steps=min_window_steps,
            max_window_steps=max_window_steps,
            td_floor=td_floor,
            td_mad_multiplier=td_mad_multiplier,
            boundary_merge_radius=boundary_merge_radius,
        )
        for episode in group_by_episode(records)
    ]

    output: dict[str, Any] = {
        "schema_version": "1.0",
        "source_csv": str(input_path),
        "configuration": {
            "min_window_steps": min_window_steps,
            "max_window_steps": max_window_steps,
            "td_floor": td_floor,
            "td_mad_multiplier": td_mad_multiplier,
            "boundary_merge_radius": boundary_merge_radius,
            "note": "TD error is used only as a critic-surprise cue; action and observable semantic changes have higher boundary priority.",
        },
        "episodes": episodes,
    }
    if include_dictionary:
        output["minigrid_semantic_dictionary"] = MINIGRID_SEMANTIC_DICTIONARY
    return output


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create deterministic candidate windows from a MiniGrid trajectory CSV."
    )
    parser.add_argument("--input", required=True, type=Path, help="Path to the input CSV file.")
    parser.add_argument("--output", required=True, type=Path, help="Path for the output JSON file.")
    parser.add_argument("--min-window-steps", type=positive_int, default=2)
    parser.add_argument("--max-window-steps", type=positive_int, default=12)
    parser.add_argument(
        "--td-floor",
        type=float,
        default=0.04,
        help="Minimum absolute TD-error surprise threshold per episode.",
    )
    parser.add_argument(
        "--td-mad-multiplier",
        type=float,
        default=2.0,
        help="Robust MAD multiplier used to detect unusually large absolute TD errors.",
    )
    parser.add_argument(
        "--boundary-merge-radius",
        type=nonnegative_int,
        default=1,
        help="Merge boundary signals occurring within this many steps.",
    )
    parser.add_argument(
        "--without-semantic-dictionary",
        action="store_true",
        help="Omit the MiniGrid semantic dictionary from the output JSON.",
    )
    parser.add_argument("--indent", type=nonnegative_int, default=2)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_window_steps < args.min_window_steps:
        parser.error("--max-window-steps must be >= --min-window-steps")
    if args.td_floor < 0:
        parser.error("--td-floor must be non-negative")
    if args.td_mad_multiplier < 0:
        parser.error("--td-mad-multiplier must be non-negative")

    try:
        records = load_csv(args.input)
        result = build_output(
            records,
            input_path=args.input,
            min_window_steps=args.min_window_steps,
            max_window_steps=args.max_window_steps,
            td_floor=args.td_floor,
            td_mad_multiplier=args.td_mad_multiplier,
            boundary_merge_radius=args.boundary_merge_radius,
            include_dictionary=not args.without_semantic_dictionary,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=args.indent)
            handle.write("\n")
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    total_windows = sum(len(episode["candidate_windows"]) for episode in result["episodes"])
    print(
        f"Wrote {len(result['episodes'])} episodes and {total_windows} candidate windows to {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
