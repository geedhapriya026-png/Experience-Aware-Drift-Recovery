"""
High-level navigation state machine that drives the robot along a path.
"""

from __future__ import annotations

from enum import Enum, auto
from typing import List, Optional, Sequence, Tuple

from core.motion_controller import MotionController
from core.path_planner import PathPlanner
from utils.geometry import Point, distance


class NavigationState(Enum):
    IDLE = auto()
    PLANNING = auto()
    ROTATING = auto()
    MOVING = auto()
    WAITING = auto()
    PAUSED = auto()
    REACHED = auto()
    CANCELLED = auto()
    FAILED = auto()


class Navigator:
    """
    Receives a destination, generates a path, and issues velocity commands
    waypoint-by-waypoint until the goal is reached or cancelled.
    """

    def __init__(
        self,
        planner: Optional[PathPlanner] = None,
        controller: Optional[MotionController] = None,
    ) -> None:
        self.planner = planner or PathPlanner()
        self.controller = controller or MotionController()

        self.state = NavigationState.IDLE
        self.path: List[Point] = []
        self.waypoint_index: int = 0
        self.destination: Optional[Point] = None
        self._paused_state: Optional[NavigationState] = None

    # ------------------------------------------------------------------
    # Public navigation API
    # ------------------------------------------------------------------

    def set_destination(
        self,
        start: Point,
        goal: Point,
        obstacles: Optional[Sequence[Tuple[float, float, float, float]]] = None,
    ) -> bool:
        """Plan a path from start to goal and arm the navigator."""
        self.destination = goal
        self.path = self.planner.plan(start, goal, obstacles)
        self.waypoint_index = 0
        if not self.path:
            self.state = NavigationState.FAILED
            return False
        self.state = NavigationState.PLANNING
        return True

    def start_navigation(self) -> None:
        if self.state in (NavigationState.PLANNING, NavigationState.IDLE) and self.path:
            self.state = NavigationState.ROTATING

    def pause_navigation(self) -> None:
        if self.state in (NavigationState.ROTATING, NavigationState.MOVING, NavigationState.WAITING):
            self._paused_state = self.state
            self.state = NavigationState.PAUSED

    def resume_navigation(self) -> None:
        if self.state == NavigationState.PAUSED and self._paused_state is not None:
            self.state = self._paused_state
            self._paused_state = None

    def cancel_navigation(self) -> None:
        self.state = NavigationState.CANCELLED
        self.path.clear()
        self.waypoint_index = 0
        self.destination = None
        self._paused_state = None

    def reset(self) -> None:
        self.state = NavigationState.IDLE
        self.path.clear()
        self.waypoint_index = 0
        self.destination = None
        self._paused_state = None

    def follow_path(self, path: List[Point]) -> None:
        """Directly load an externally computed path."""
        self.path = list(path)
        self.waypoint_index = 0
        self.destination = path[-1] if path else None
        self.state = NavigationState.PLANNING

    # ------------------------------------------------------------------
    # Per-frame update
    # ------------------------------------------------------------------

    def update(
        self,
        current_pose: Tuple[float, float, float],
    ) -> Tuple[float, float]:
        """
        Advance the navigation state machine and return
        (linear_cmd, angular_cmd) for the motion controller / kinematics.
        """
        if self.state in (
            NavigationState.IDLE,
            NavigationState.REACHED,
            NavigationState.CANCELLED,
            NavigationState.FAILED,
            NavigationState.PAUSED,
        ):
            return 0.0, 0.0

        if not self.path or self.waypoint_index >= len(self.path):
            self.state = NavigationState.REACHED
            return 0.0, 0.0

        x, y, heading = current_pose
        current = (x, y)
        target = self.path[self.waypoint_index]
        is_final = self.waypoint_index == len(self.path) - 1

        # Check arrival at current waypoint
        if self.controller.is_at_waypoint(current, target):
            self.waypoint_index += 1
            if self.waypoint_index >= len(self.path):
                self.state = NavigationState.REACHED
                return 0.0, 0.0
            target = self.path[self.waypoint_index]
            is_final = self.waypoint_index == len(self.path) - 1
            self.state = NavigationState.ROTATING

        # Heading alignment check
        desired_heading = self.controller.required_heading(current, target)
        if self.state == NavigationState.ROTATING:
            if self.controller.is_heading_aligned(heading, desired_heading):
                self.state = NavigationState.MOVING
            else:
                angular = self.controller.compute_heading_command(heading, desired_heading)
                return 0.0, angular

        # Moving toward waypoint
        if self.state == NavigationState.MOVING:
            linear, angular = self.controller.compute_velocity_commands(
                current_pose, target, final_goal=is_final
            )
            return linear, angular

        return 0.0, 0.0

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def is_navigating(self) -> bool:
        return self.state in (
            NavigationState.PLANNING,
            NavigationState.ROTATING,
            NavigationState.MOVING,
            NavigationState.WAITING,
        )

    @property
    def is_goal_reached(self) -> bool:
        return self.state == NavigationState.REACHED

    @property
    def current_waypoint(self) -> Optional[Point]:
        if 0 <= self.waypoint_index < len(self.path):
            return self.path[self.waypoint_index]
        return None

    @property
    def remaining_waypoints(self) -> int:
        return max(0, len(self.path) - self.waypoint_index)

    def distance_to_goal(self, current: Point) -> float:
        if self.destination is None:
            return 0.0
        return distance(current, self.destination)
