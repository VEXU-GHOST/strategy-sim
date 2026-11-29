"""Read the logger's CSV snapshots as a Manim-independent replay timeline."""

from __future__ import annotations

from bisect import bisect_right
import csv
from dataclasses import dataclass
import math
import os
from pathlib import Path

RECORDINGS = Path(__file__).resolve().parents[1] / "logger" / "run_files"
STAMP = ("step_number", "simulation_time_seconds")
POINT = ("x_ft", "y_ft")
COLUMNS = {
    "match": ("time_remaining_seconds", "red_score", "blue_score", "match_ended",
              "board_rows", "board_columns", "cells_per_foot"),
    "robots": ("robot_id", *POINT, "team", "heading_degrees", "parked", "task_action", "task_phase"),
    "goals": ("goal_id", *POINT, "stack_size"),
    "goal_stack": ("goal_id", "stack_index", "item_type", "visible_face"),
    "loose_objects": (*POINT, "item_type", "quantity"),
    "toggles": (*POINT, "owner"),
    "matchloaders": (*POINT, "team"),
    "parking_zones": ("team", "min_x_ft", "min_y_ft", "max_x_ft", "max_y_ft"),
    "outcomes": ("robot_id", "status", "reason"),
}
Row = dict[str, str]


def recording_path() -> Path:
    """Resolve the requested recording or select the most recently written match."""
    if selection := os.environ.get("VEX_REPLAY_DIR"):
        path = Path(selection).expanduser().resolve()
        if not (path / "match.csv").is_file():
            raise FileNotFoundError(f"No match.csv in VEX_REPLAY_DIR: {path}")
        return path
    matches = list(RECORDINGS.glob("*/match.csv"))
    if not matches:
        raise FileNotFoundError(
            f"No recordings in {RECORDINGS}. Run strategy_rl/run.py --record demo first."
        )
    return max(matches, key=lambda path: (path.stat().st_mtime_ns, path.parent.name)).parent


@dataclass(frozen=True)
class Snapshot:
    """Keep the match row and entity rows belonging to one logged tick."""

    match: Row
    entities: dict[str, list[Row]]

    @property
    def time(self) -> float:
        """Read the simulator timestamp in seconds."""
        return float(self.match["simulation_time_seconds"])


@dataclass(frozen=True)
class Replay:
    """Index snapshots by timestamp for frame-by-frame playback."""

    snapshots: tuple[Snapshot, ...]
    times: tuple[float, ...]

    @property
    def duration(self) -> float:
        """Use the elapsed simulation time in this recording as the playback duration."""
        return self.times[-1] - self.times[0]

    def at(self, elapsed: float) -> Snapshot:
        """Hold the latest snapshot at or before the current video time."""
        index = bisect_right(self.times, self.times[0] + elapsed + 1e-9) - 1
        return self.snapshots[max(0, index)]


def _rows(folder: Path, table: str):
    """Check the required CSV columns and yield fully populated rows."""
    path = folder / f"{table}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := set((*STAMP, *COLUMNS[table])).difference(reader.fieldnames or ()):
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path} has an incomplete row at line {reader.line_num}")
            yield row


def load_replay(folder: Path) -> Replay:
    """Join tick tables from one recording and reject inconsistent timestamps."""
    by_step = {}
    for row in _rows(folder, "match"):
        step = int(row["step_number"])
        if step in by_step:
            raise ValueError(f"match.csv has a duplicate tick at step {step}")
        by_step[step] = Snapshot(row, {table: [] for table in COLUMNS if table != "match"})
    if not by_step:
        raise ValueError(f"No ticks in {folder / 'match.csv'}")
    steps = sorted(by_step)
    snapshots = tuple(by_step[step] for step in steps)
    times = tuple(snapshot.time for snapshot in snapshots)
    if (steps != list(range(steps[0], steps[-1] + 1))
            or not all(map(math.isfinite, times))
            or any(after <= before for before, after in zip(times, times[1:]))):
        raise ValueError(f"{folder / 'match.csv'} must contain consecutive ticks in simulation time")
    for table in COLUMNS.keys() - {"match"}:
        for row in _rows(folder, table):
            snapshot = by_step.get(int(row["step_number"]))
            if snapshot is None or snapshot.time != float(row["simulation_time_seconds"]):
                raise ValueError(f"{table}.csv has an unmatched tick at step {row['step_number']}")
            snapshot.entities[table].append(row)
    robot_ids = {row["robot_id"] for row in snapshots[0].entities["robots"]}
    goal_ids = {row["goal_id"] for row in snapshots[0].entities["goals"]}
    if not robot_ids:
        raise ValueError("robots.csv has no robots at the first tick")
    for snapshot in snapshots:
        step = snapshot.match["step_number"]
        robots = [row["robot_id"] for row in snapshot.entities["robots"]]
        goals = [row["goal_id"] for row in snapshot.entities["goals"]]
        if len(robots) != len(robot_ids) or set(robots) != robot_ids:
            raise ValueError(f"robots.csv has missing or duplicate robots at step {step}")
        if len(goals) != len(goal_ids) or set(goals) != goal_ids:
            raise ValueError(f"goals.csv has missing or duplicate goals at step {step}")
        sizes = {goal["goal_id"]: int(goal["stack_size"]) for goal in snapshot.entities["goals"]}
        stacks = {goal_id: [] for goal_id in sizes}
        for item in snapshot.entities["goal_stack"]:
            if item["goal_id"] not in stacks:
                raise ValueError(f"goal_stack.csv has an unknown goal at step {step}")
            stacks[item["goal_id"]].append(int(item["stack_index"]))
        if any(sorted(stacks[goal_id]) != list(range(size)) for goal_id, size in sizes.items()):
            raise ValueError(f"goal_stack.csv does not match the goal sizes at step {step}")
    return Replay(snapshots, times)
