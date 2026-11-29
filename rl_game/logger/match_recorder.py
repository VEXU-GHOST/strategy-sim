"""Write tick snapshots, submissions, and outcomes as relational match CSVs."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp

from env.vex_field_environment.states import ITEM_TYPES

TICK_KEY = ("step_number", "simulation_time_seconds")
OWNERS = ("neutral", "red", "blue")
CARRIED = tuple(f"carried_{item}" for item in ITEM_TYPES)
STOCK = tuple(f"stock_{item}" for item in ITEM_TYPES)
INITIAL_STOCK = tuple(f"initial_stock_{item}" for item in ITEM_TYPES)
SCHEMAS = {
    "match": ("time_remaining_seconds", "tick_duration_seconds", "red_score", "blue_score",
              "match_ended", "red_native_score", "blue_native_score", "red_autonomous_bonus",
              "blue_autonomous_bonus", "red_awp_met", "blue_awp_met", "board_layers",
              "board_rows", "board_columns", "cells_per_foot"),
    "robots": ("robot_id", "team", "x_ft", "y_ft", "heading_degrees", "grid_row", "grid_column",
               *CARRIED, "parked", "busy", "task_action", "task_target", "task_item", "task_face",
               "task_phase", "task_started_at_seconds", "task_estimated_duration_seconds",
               "task_remaining_seconds", "interaction_remaining_seconds", "route_step_index",
               "route_step_count", "route_progress", "route_end_x_ft", "route_end_y_ft",
               "route_end_heading_degrees", "wheels_active", "claw_active"),
    "goals": ("goal_id", "x_ft", "y_ft", "quadrant", "capacity", "stack_size"),
    "goal_stack": ("goal_id", "stack_index", "item_type", "visible_face"),
    "loose_objects": ("object_id", "channel", "item_type", "grid_row", "grid_column",
                      "x_ft", "y_ft", "quantity"),
    "quadrants": ("quadrant", "owner_code", "owner"),
    "toggles": ("toggle_id", "x_ft", "y_ft", "quadrant", "owner_code", "owner"),
    "matchloaders": ("matchloader_id", "x_ft", "y_ft", "configured_x_ft", "configured_y_ft",
                     "team", *STOCK, *INITIAL_STOCK),
    "parking_zones": ("parking_zone_id", "team", "min_x_ft", "max_x_ft", "min_y_ft", "max_y_ft"),
    "submissions": ("submission_id", "robot_id", "action_id", "action", "target", "object_type",
                    "native_action", "native_target", "native_item", "native_face", "native_x_ft",
                    "native_y_ft", "native_angle_degrees", "native_heading_degrees",
                    "dispatched_action", "status", "reason"),
    "outcomes": ("robot_id", "submission_id", "action", "target", "reward", "status",
                 "success", "reason", "remaining_time_seconds"),
    "events": ("event_index", "robot_id", "submission_id", "action", "status", "success", "reason"),
    "decisions": ("submission_id", "robot_id", "start_step_number", "start_time_seconds",
                  "reward", "match_ended"),
}


@dataclass(frozen=True)
class Submission:
    """Keep the dispatch ID, robot, time, and action used to link later CSV rows."""
    submission_id: int
    robot_id: str
    step_number: int
    time: float
    action: str | None
    target: str | None


class MatchRecorder:
    """Write one match as related CSV tables keyed by tick and action submission."""
    def __init__(self, output_dir: Path, active: set[MatchRecorder],
                 on_start: Callable[[Path], None] | None = None):
        """Initialize file management, action IDs, and the buffer for early submissions."""
        self.output_dir = output_dir
        self.active = active
        self.on_start = on_start
        self.files = ExitStack()
        self.writers = {}
        self.submissions: dict[str, Submission] = {}
        self.initial_submissions = []
        self.submission_count = 0

    def start(self, engine, *, strategy=None):
        """Create a unique match folder once, write headers and initial state, then flush queued actions."""
        if self.writers:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix="match-", dir=self.output_dir))
        with ExitStack() as files:
            for name, columns in SCHEMAS.items():
                stream = files.enter_context((folder / f"{name}.csv").open(
                    "x", encoding="utf-8", newline=""))
                writer = csv.DictWriter(stream, fieldnames=(*TICK_KEY, *columns))
                writer.writeheader()
                self.writers[name] = writer
            self.files = files.pop_all()
        self.active.add(self)
        self._snapshot(engine.field_state, engine.state(), 0.0, strategy=strategy)
        self.writers["submissions"].writerows(self.initial_submissions)
        self.initial_submissions.clear()
        if self.on_start is not None:
            self.on_start(folder)

    def close(self):
        """Flush and close the CSV streams and remove this writer from the active set."""
        self.files.close()
        self.active.discard(self)

    @staticmethod
    def stamp(field):
        """Read the current tick number and simulation time as a shared row key."""
        return dict(step_number=field.step_count, simulation_time_seconds=field.time)

    def _write(self, table, stamp, **columns):
        """Merge the tick key with table-specific values and write one CSV row."""
        self.writers[table].writerow({**stamp, **columns})

    def submit(self, field, robot_id, *, action_id=None, action=None, native=None,
               dispatched=None, reason=None, stamp=None):
        """Assign an ID, link dispatched tasks by robot, and write or queue the submission."""
        self.submission_count += 1
        if stamp is None:
            stamp = self.stamp(field)
        native_x, native_y = native.position if native and native.position is not None else (None, None)
        row = dict(**stamp, submission_id=self.submission_count, robot_id=robot_id,
                   action_id=action_id, action=action.verb if action else native.verb if native else None,
                   target=action.target if action else native.target if native else None,
                   object_type=action.object_type if action else native.item if native else None,
                   native_action=native.verb if native else None,
                   native_target=native.target if native else None,
                   native_item=native.item if native else None,
                   native_face=native.face if native else None,
                   native_x_ft=native_x, native_y_ft=native_y,
                   native_angle_degrees=native.angle if native else None,
                   native_heading_degrees=native.heading if native else None,
                   dispatched_action=dispatched.verb if dispatched else None,
                   status="accepted" if reason is None else "rejected", reason=reason)
        submission = Submission(
            self.submission_count, robot_id, stamp["step_number"], stamp["simulation_time_seconds"],
            dispatched.verb if dispatched else row["action"],
            dispatched.target if dispatched else row["target"])
        if dispatched is not None:
            self.submissions[robot_id] = submission
        if self.writers:
            self.writers["submissions"].writerow(row)
        else:
            self.initial_submissions.append(row)
        return submission

    def tick(self, engine, snapshot, rewards, info, *, strategy=None, rejected=None):
        """Write the snapshot, link robot outcomes and events to submissions, and retire finished tasks."""
        field = engine.field_state
        self._snapshot(field, snapshot, info["delta_time"], strategy=strategy)
        stamp = self.stamp(field)
        results = info["results"]
        for robot_id, reward in rewards.items():
            result = results.get(robot_id, {})
            if rejected and result.get("status") == "rejected":
                submission = rejected.get(robot_id)
            else:
                submission = self.submissions.get(robot_id)
            self._write("outcomes", stamp, robot_id=robot_id, reward=reward,
                        submission_id=submission.submission_id if submission else None,
                        action=submission.action if submission else None,
                        target=submission.target if submission else None,
                        status=result.get("status", "idle"), success=result.get("success"),
                        reason=result.get("reason"), remaining_time_seconds=result.get("remaining_time"))
        for index, event in enumerate(info["events"]):
            robot_id = event["robot_id"]
            submission = self.submissions.get(robot_id)
            self._write("events", stamp, event_index=index, robot_id=robot_id,
                        submission_id=submission.submission_id if submission else None,
                        action=event.get("action") or (submission.action if submission else None),
                        status=event["status"], success=event["success"], reason=event["reason"])
        for robot_id, result in results.items():
            if result["status"] in ("complete", "failed"):
                self.submissions.pop(robot_id, None)

    def decision(self, env, submission, reward):
        """Join a policy reward to its dispatch and ending tick, then close a finished match."""
        self._write("decisions", self.stamp(env.field), submission_id=submission.submission_id,
                    robot_id=submission.robot_id, start_step_number=submission.step_number,
                    start_time_seconds=submission.time, reward=reward, match_ended=env.done)
        if env.done:
            self.close()

    def _snapshot(self, field, state, dt, *, strategy):
        """Write scores, robots, ordered stacks, sparse objects, and controls for one tick."""
        stamp = self.stamp(field)
        native_red, native_blue = state["scores"]
        red, blue = strategy.scores(include_midfield=state["done"]) if strategy else state["scores"]
        red_bonus, blue_bonus = strategy.auto_bonus if strategy else (None, None)
        red_awp, blue_awp = strategy.awp_met if strategy else (None, None)
        layers, rows, cols = state["board"].shape
        self._write("match", stamp, time_remaining_seconds=state["time_remaining"],
                    tick_duration_seconds=dt, red_score=red, blue_score=blue,
                    match_ended=state["done"], red_native_score=native_red, blue_native_score=native_blue,
                    red_autonomous_bonus=red_bonus, blue_autonomous_bonus=blue_bonus,
                    red_awp_met=red_awp, blue_awp_met=blue_awp, board_layers=layers,
                    board_rows=rows, board_columns=cols, cells_per_foot=field.cells_per_foot)
        for robot_id, robot in state["robots"].items():
            self._robot(stamp, robot_id, robot, field.robots[robot_id].task)
        for goal_id, goal in state["goals"].items():
            x, y = goal["position"]
            self._write("goals", stamp, goal_id=goal_id, x_ft=x, y_ft=y, quadrant=goal["quadrant"],
                        capacity=goal["capacity"], stack_size=len(goal["stack"]))
            for index, item in enumerate(goal["stack"]):
                self._write("goal_stack", stamp, goal_id=goal_id, stack_index=index,
                            item_type=item["item"], visible_face=item["face"])
        for obj in state["objects"]:
            x, y = obj["position"]
            self._write("loose_objects", stamp, object_id=obj["object_id"], channel=obj["channel"],
                        item_type=obj["item"], grid_row=obj["row"], grid_column=obj["col"],
                        x_ft=x, y_ft=y, quantity=obj["count"])
        self._controls(field, stamp, state)

    def _robot(self, stamp, robot_id, robot, task):
        """Expand cargo by type and derive route progress from the current and total movement steps."""
        task_columns = {}
        if task is not None:
            steps = len(task.poses) - 1
            end = task.poses[-1]
            task_columns = dict(task_item=task.action.item, task_face=task.action.face,
                                task_started_at_seconds=task.started_at,
                                task_estimated_duration_seconds=task.estimated_duration,
                                interaction_remaining_seconds=task.interaction_remaining,
                                route_step_index=task.path_index, route_step_count=steps,
                                route_progress=task.path_index / steps if steps else 1.0,
                                route_end_x_ft=end.x, route_end_y_ft=end.y,
                                route_end_heading_degrees=end.theta)
        x, y = robot["position"]
        self._write("robots", stamp, robot_id=robot_id, team=robot["team"], x_ft=x, y_ft=y,
                    heading_degrees=robot["heading"], grid_row=robot["row"], grid_column=robot["col"],
                    **dict(zip(CARRIED, robot["held_items"])), parked=robot["parked"],
                    busy=robot["busy"], task_action=robot["current_action"], task_target=robot["target"],
                    task_phase=robot["phase"], task_remaining_seconds=robot["remaining_time"],
                    wheels_active=robot["wheels_active"], claw_active=robot["claw_active"],
                    **task_columns)

    def _controls(self, field, stamp, state):
        """Map owner codes to teams and write toggle state, loader stock, and parking bounds."""
        for quadrant, owner in enumerate(state["zoneColors"]):
            self._write("quadrants", stamp, quadrant=quadrant, owner_code=owner, owner=OWNERS[owner])
        for toggle_id, toggle in state["toggles"].items():
            x, y = toggle["position"]
            owner = toggle["owner"]
            self._write("toggles", stamp, toggle_id=toggle_id, x_ft=x, y_ft=y,
                        quadrant=toggle["quadrant"], owner_code=owner, owner=OWNERS[owner])
        for config in field.config["layout"].get("matchloaders", []):
            loader_id = config["id"]
            loader = state["matchloaders"][loader_id]
            x, y = loader["position"]
            config_x, config_y = config["position"]
            initial = config.get("stock", {})
            self._write("matchloaders", stamp, matchloader_id=loader_id, x_ft=x, y_ft=y,
                        configured_x_ft=config_x, configured_y_ft=config_y, team=loader["team"],
                        **dict(zip(STOCK, (loader["stock"][item] for item in ITEM_TYPES))),
                        **dict(zip(INITIAL_STOCK, (initial.get(item, 0) for item in ITEM_TYPES))))
        for zone_id, zone in state["parking_zones"].items():
            min_x, max_x, min_y, max_y = zone["bounds"]
            self._write("parking_zones", stamp, parking_zone_id=zone_id, team=zone.get("team"),
                        min_x_ft=min_x, max_x_ft=max_x, min_y_ft=min_y, max_y_ft=max_y)
