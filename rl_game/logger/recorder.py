"""CSV recording for the strategy field backend.

Join snapshot tables on step_number within a match folder. Step 0 is the
reset state; later snapshots are taken after each engine tick resolves and
before dispatching replacement tasks. Submission rows use the tick at which
the action was dispatched; outcome and event rows use the tick that ran it.
Robot coordinates are centered feet and grid coordinates may be fractional.
Stack indices are zero-based, from the bottom. Loose objects are sparse:
absent channel/row/column entries are zero in the five-layer board.
"""


from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from .match_recorder import ITEM_TYPES, SCHEMAS, TICK_KEY, MatchRecorder, Submission

DEFAULT_OUTPUT_DIR = Path(__file__).with_name("run_files")

@contextmanager
def record_matches(output_dir: str | Path = DEFAULT_OUTPUT_DIR):
    """Yield the recorded match folders and close any open CSVs on exit."""
    from vex_rl.field_backend import match_recorder_factory

    active = set()
    folders: list[Path] = []
    token = match_recorder_factory.set(lambda: MatchRecorder(Path(output_dir), active, folders.append))
    try:
        yield folders
    finally:
        match_recorder_factory.reset(token)
        for recorder in tuple(active):
            recorder.close()


class CSVLogger:
    """Wrap native GameEnv calls and forward actions and tick results to MatchRecorder."""

    def __init__(self, env, output_dir: str | Path = DEFAULT_OUTPUT_DIR):
        """Bind the environment and create a writer dedicated to this match."""
        self.env = env
        self.recorder = MatchRecorder(Path(output_dir), set())

    def __enter__(self):
        """Open the match CSVs and write the state before the first logged tick."""
        self.recorder.start(self.env)
        return self

    def __exit__(self, *_):
        """Close all match streams, including when the caller raises an exception."""
        self.recorder.close()

    def start_action(self, robot_id, action):
        """Dispatch without stepping and log the accepted task or rejection reason."""
        field = self.env.field_state
        try:
            task = self.env.start_action(robot_id, action)
        except ValueError as exc:
            self.recorder.submit(field, robot_id, native=action, reason=str(exc))
            raise
        self.recorder.submit(field, robot_id, native=action, dispatched=task.action)
        return task

    def step(self, actions=None):
        """Capture the pre-tick clock and busy robots, step once, then log outcomes and state."""
        field = self.env.field_state
        stamp = self.recorder.stamp(field)
        busy = {rid for rid, robot in field.robots.items() if robot.task is not None}
        state, rewards, done, info = self.env.step(actions)
        rejected = {}
        for rid, action in (actions or {}).items():
            result = info["results"].get(rid, {})
            reason = "robot_busy" if rid in busy else None
            if result.get("status") == "rejected":
                reason = result["reason"]
            submission = self.recorder.submit(
                field, rid, native=action, dispatched=action if reason is None else None,
                reason=reason, stamp=stamp)
            if reason is not None:
                rejected[rid] = submission
        self.recorder.tick(self.env, state, rewards, info, rejected=rejected)
        return state, rewards, done, info
