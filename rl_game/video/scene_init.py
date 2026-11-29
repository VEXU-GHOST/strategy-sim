"""Render a field match with Manim using the logger's tick snapshots.

From the video folder, run: python -B -m manim -ql scene_init.py VexSim
Set VEX_REPLAY_DIR to choose a match folder. The default is the latest recording.
Edit vid_inputs.json to change the appearance.
"""

from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np
from manim import (
    DOWN, LEFT, RIGHT, UP, Circle, Line, Polygon, Rectangle, RoundedRectangle,
    Scene, Square, Text, UpdateFromAlphaFunc, VGroup, config, linear, tempconfig,
)

if __package__ in sys.modules:
    from .replay import Snapshot, load_replay, recording_path
else:
    from replay import Snapshot, load_replay, recording_path


class VexSim(Scene):
    """Display logged robot poses, field objects, and scores on the match clock."""

    def construct(self) -> None:
        """Build the stage and advance it using the recording's timestamps."""
        style_file = Path(__file__).with_name("vid_inputs.json")
        self.style = json.loads(style_file.read_text(encoding="utf-8"))
        self.colors = self.style["colors"]
        self.camera.background_color = self.colors["background"]

        replay = load_replay(recording_path())
        initial = replay.snapshots[0]
        self._layout(initial.match)
        self.add(self._board(), self._spawn_markers(initial), self.panel)
        dynamic = VGroup()
        self.add(dynamic)
        self.displayed_step = None
        self._show(dynamic, initial)
        with tempconfig({"disable_caching": True}):
            if replay.duration > 0:
                def update(layer, alpha):
                    self._show(layer, replay.at(alpha * replay.duration))

                self.play(UpdateFromAlphaFunc(dynamic, update, rate_func=linear),
                          run_time=replay.duration)
            self._show(dynamic, replay.snapshots[-1])
            self.wait(0.75)

    def get_moving_and_static_mobjects(self, animations):
        """Render moving groups through their roots so each frame uses their current children."""
        moving, static = super().get_moving_and_static_mobjects(animations)
        # Cairo retains this list for the full animation. Keeping the children
        # here too would draw the first tick's children after we replace them.
        descendants = {child for group in moving for child in group.get_family()[1:]}
        return [mob for mob in moving if mob not in descendants], static

    def _layout(self, match: dict[str, str]) -> None:
        """Scale the logged grid to fit beside the scoreboard."""
        cells_per_foot = float(match["cells_per_foot"])
        width_ft = (int(match["board_columns"]) - 1) / cells_per_foot
        height_ft = (int(match["board_rows"]) - 1) / cells_per_foot
        extent = min(config.frame_height - 0.9, config.frame_width * 0.53)
        self.scale_ft = extent / max(width_ft, height_ft)
        self.field_width = width_ft * self.scale_ft
        self.field_height = height_ft * self.scale_ft
        panel_width = min(config.frame_width - self.field_width - 1.15, 5.7)
        gap = 0.5
        left_edge = -(self.field_width + panel_width + gap) / 2
        self.origin = np.array([left_edge + self.field_width / 2, 0.0, 0.0])
        self.panel = RoundedRectangle(width=panel_width, height=self.field_height, corner_radius=0.17,
                                      stroke_width=1, color=self.colors["grid"],
                                      fill_color=self.colors["panel"], fill_opacity=1)
        self.panel.move_to([left_edge + self.field_width + gap + panel_width / 2, 0, 0])

    def _board(self) -> VGroup:
        """Draw the field bounds and a visual grid scaled to the logged board."""
        floor = Rectangle(width=self.field_width, height=self.field_height,
                          color=self.colors["border"], stroke_width=2,
                          fill_color=self.colors["field"], fill_opacity=1)
        lines = VGroup()
        for fraction in (-0.25, 0.0, 0.25):
            x = fraction * self.field_width
            y = fraction * self.field_height
            lines.add(
                Line([x, -self.field_height / 2, 0], [x, self.field_height / 2, 0],
                     color=self.colors["grid"], stroke_width=1),
                Line([-self.field_width / 2, y, 0], [self.field_width / 2, y, 0],
                     color=self.colors["grid"], stroke_width=1),
            )
        return VGroup(floor, lines).shift(self.origin)

    def _point(self, row: dict[str, str]) -> np.ndarray:
        """Map centered simulation feet into the Manim scene."""
        return self.origin + self.scale_ft * np.array([float(row["x_ft"]), float(row["y_ft"]), 0])

    def _spawn_markers(self, initial: Snapshot) -> VGroup:
        """Draw a fixed, team-colored square at each robot's first logged position."""
        side = 2.5 * self.style["markers"]["robot_radius"]
        return VGroup(*(
            Square(side_length=side, color=self.colors[row["team"]], stroke_width=1.75,
                   stroke_opacity=0.55, fill_opacity=0).move_to(self._point(row))
            for row in initial.entities["robots"]
        ))

    @lru_cache(maxsize=256)
    def _text(self, value: str, size: str, color: str) -> Text:
        """Reuse shaped text for labels and values that recur across ticks."""
        return Text(value, font=self.style["font"], font_size=self.style["font_sizes"][size],
                    color=self.colors[color])

    def _label(self, value: str, size: str = "label", color: str = "text") -> Text:
        """Copy a cached text label so it can be positioned independently."""
        return self._text(value, size, color).copy()

    def _piece(self, kind: str, face: str = "") -> VGroup:
        """Draw each cup or pin, using the logged visible face for scored pins."""
        r = self.style["markers"]["piece_radius"]
        stroke = self.colors["ink"]
        if kind == "cup":
            return VGroup(Circle(radius=r, color=stroke, stroke_width=1.1,
                                 fill_color=self.colors["cup"], fill_opacity=1))
        left, right = (face, face) if face else kind.split("_")
        return VGroup(
            Polygon(UP * r, LEFT * r, DOWN * r, color=stroke, stroke_width=0.8,
                    fill_color=self.colors[left], fill_opacity=1),
            Polygon(UP * r, RIGHT * r, DOWN * r, color=stroke, stroke_width=0.8,
                    fill_color=self.colors[right], fill_opacity=1),
        )

    def _loose_pieces(self, rows: list[dict[str, str]]) -> VGroup:
        """Keep co-located object types visible and label quantities above one."""
        by_point = defaultdict(VGroup)
        for row in rows:
            piece = self._piece(row["item_type"])
            if int(row["quantity"]) > 1:
                piece.add(self._label("×" + row["quantity"], "badge").next_to(piece, RIGHT, buff=0.025))
            by_point[tuple(self._point(row))].add(piece)
        return VGroup(*(pieces.arrange(RIGHT, buff=0.025).move_to(point)
                        for point, pieces in by_point.items()))

    def _goals(self, snapshot: Snapshot) -> VGroup:
        """Draw goal rings and their contents in recorded stack order."""
        stacks = defaultdict(list)
        for item in snapshot.entities["goal_stack"]:
            stacks[item["goal_id"]].append(item)
        goals = VGroup()
        for row in snapshot.entities["goals"]:
            goal = Circle(radius=self.style["markers"]["goal_radius"], color=self.colors["border"],
                          stroke_width=1.5, fill_color=self.colors["ink"], fill_opacity=1)
            goal.move_to(self._point(row))
            goals.add(goal, self._label(row["goal_id"], "badge", "muted").next_to(goal, UP, buff=0.035))
            if stack := stacks[row["goal_id"]]:
                pieces = VGroup(*(self._piece(item["item_type"], item["visible_face"])
                                  for item in sorted(stack, key=lambda item: int(item["stack_index"]))))
                pieces.arrange(RIGHT, buff=0.018)
                if pieces.width > 0.95:
                    pieces.scale_to_fit_width(0.95)
                goals.add(pieces.next_to(goal, DOWN, buff=0.035))
        return goals

    def _controls(self, snapshot: Snapshot) -> VGroup:
        """Draw parking bounds, toggle owners, and the stock at each loader."""
        markers = VGroup()
        r = self.style["markers"]["control_radius"]
        for row in snapshot.entities["parking_zones"]:
            xmin, ymin, xmax, ymax = (float(row[name]) for name in
                                      ("min_x_ft", "min_y_ft", "max_x_ft", "max_y_ft"))
            zone = Rectangle(width=(xmax - xmin) * self.scale_ft,
                             height=(ymax - ymin) * self.scale_ft, stroke_width=1.25,
                             color=self.colors[row["team"] or "neutral"])
            center = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2, 0])
            markers.add(zone.move_to(self.origin + self.scale_ft * center))
        for row in snapshot.entities["toggles"]:
            toggle = Square(side_length=2 * r, stroke_width=1, color=self.colors["ink"],
                            fill_color=self.colors[row["owner"]], fill_opacity=1)
            markers.add(toggle.move_to(self._point(row)))
        for row in snapshot.entities["matchloaders"]:
            color = row["team"] or "neutral"
            point = self._point(row)
            loader = Square(side_length=2 * r, stroke_width=1.5, color=self.colors[color],
                            fill_color=self.colors["ink"], fill_opacity=1).rotate(math.pi / 4)
            loader.move_to(point)
            stock = sum(int(value) for key, value in row.items() if key.startswith("stock_"))
            inward = LEFT if point[0] > self.origin[0] else RIGHT
            markers.add(loader, self._label(str(stock), "badge", color).next_to(loader, inward, buff=0.05))
        return markers

    def _robot(self, row: dict[str, str]) -> VGroup:
        """Place the robot and heading arrow at the exact logged pose."""
        p = self._point(row)
        r = self.style["markers"]["robot_radius"]
        angle = math.radians(float(row["heading_degrees"]))
        nose = np.array([math.cos(angle), math.sin(angle), 0])
        side = np.array([-nose[1], nose[0], 0])
        body = Circle(radius=r, color=self.colors[row["team"]], stroke_width=2.8,
                      fill_color=self.colors["ink"], fill_opacity=1).move_to(p)
        pointer = Polygon(p + r * 0.8 * nose, p + r * (-0.3 * nose + 0.34 * side),
                          p + r * (-0.3 * nose - 0.34 * side), stroke_width=0,
                          fill_color=self.colors[row["team"]], fill_opacity=1)
        label = self._label(row["robot_id"], "badge").next_to(body, UP, buff=0.045)
        return VGroup(body, pointer, label)

    def _scoreboard(self, snapshot: Snapshot) -> VGroup:
        """Show the logger's clock, scores, and robot task and cargo summaries."""
        match = snapshot.match
        remaining = round(100 * float(match["time_remaining_seconds"]))
        minutes, remainder = divmod(remaining, 6000)
        scoreboard = VGroup(
            self._label("Match ended" if match["match_ended"] == "True" else "Match replay", "title"),
            self._label(f"{minutes:02d}:{remainder / 100:05.2f}", "timer"),
        )
        scores = VGroup(*(self._label(f"{team.upper()}  {float(match[f'{team}_score']):g}", "score", team)
                          for team in ("red", "blue"))).arrange(RIGHT, buff=0.55)
        scoreboard.add(scores)
        failures = {row["robot_id"]: row["reason"] for row in snapshot.entities["outcomes"]
                    if row["status"] in ("failed", "rejected")}
        for row in snapshot.entities["robots"]:
            rid = row["robot_id"]
            detail = failures.get(rid)
            action = row["task_action"]
            phase = row["task_phase"]
            status = f"{action}  ·  {phase}" if action else phase
            if detail:
                status = detail.replace("_", " ")
            if row["parked"] == "True":
                status += "  ·  parked"
            label = VGroup(self._label(rid, "detail", row["team"]),
                           self._label(status, "detail", "failure" if detail else "muted"))
            label.arrange(RIGHT, buff=0.15)
            items = [self._piece(key.removeprefix("carried_")) for key, qty in row.items()
                     if key.startswith("carried_") for _ in range(int(qty))]
            if items:
                label.add(VGroup(*items).arrange(RIGHT, buff=0.04).next_to(label, RIGHT, buff=0.15))
            scoreboard.add(label)
        scoreboard.arrange(DOWN, buff=0.26, aligned_edge=LEFT)
        if scoreboard.width > self.panel.width - 0.65:
            scoreboard.scale_to_fit_width(self.panel.width - 0.65)
        if scoreboard.height > self.panel.height - 0.75:
            scoreboard.scale_to_fit_height(self.panel.height - 0.75)
        scoreboard.align_to(self.panel, UP).align_to(self.panel, LEFT).shift(0.33 * (DOWN + RIGHT))
        return scoreboard

    def _show(self, layer: VGroup, snapshot: Snapshot) -> None:
        """Replace the dynamic layer once whenever playback enters a new tick."""
        step = snapshot.match["step_number"]
        if step == self.displayed_step:
            return
        layer.remove(*list(layer.submobjects))
        layer.add(self._controls(snapshot), self._loose_pieces(snapshot.entities["loose_objects"]),
                  self._goals(snapshot), VGroup(*(self._robot(row) for row in snapshot.entities["robots"])),
                  self._scoreboard(snapshot))
        self.displayed_step = step
