"""Modular low-level command interpreter for robot waypoint execution.

Decouples the high-level SGNN orchestrator from robot steering/actuation.
Provides:
- WaypointCommand & RobotState data models
- Abstract CommandInterpreter interface
- DotInterpreter: holonomic 2D circle physics for fast v0.4 training/eval
- ROS2Interpreter: modular stub for future ROS 2 Jazzy Nav2/action deployment
- resample_waypoints: adjustable waypoint coarseness filter
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Literal, Optional, Sequence, Tuple

from .world_map import WorldMap

WaypointAction = Literal["MOVE", "LOAD", "UNLOAD"]


@dataclass(frozen=True)
class WaypointCommand:
    """Single streamed navigation/manipulation command for a robot."""

    robot_id: int
    x: float
    y: float
    action: WaypointAction = "MOVE"
    speed_hint: float = 1.0
    item_uid: Optional[str] = None
    location_id: Optional[str] = None


@dataclass
class RobotState:
    """Observable low-level robot state returned by CommandInterpreter."""

    robot_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    carrying: Optional[str] = None
    carrying_uid: Optional[str] = None
    active_command: Optional[WaypointCommand] = None
    queue_len: int = 0
    status: str = "IDLE"  # IDLE | MOVING | LOADED | UNLOADED | BLOCKED


def resample_waypoints(
    commands: Sequence[WaypointCommand],
    coarseness: float = 0.0,
) -> List[WaypointCommand]:
    """Adjust waypoint stream coarseness while preserving LOAD/UNLOAD stops.

    Args:
        commands: Raw ordered WaypointCommand sequence for a single robot.
        coarseness: Minimum Euclidean spacing (meters) between consecutive
            MOVE waypoints. Values <= 0 keep all waypoints. LOAD/UNLOAD
            commands and the final waypoint are always preserved.
    """
    if coarseness <= 0.0 or len(commands) <= 2:
        return list(commands)

    filtered: List[WaypointCommand] = []
    last_kept: Optional[WaypointCommand] = None

    for idx, cmd in enumerate(commands):
        is_last = idx == len(commands) - 1
        is_action = cmd.action in ("LOAD", "UNLOAD")
        if last_kept is None or is_action or is_last:
            filtered.append(cmd)
            last_kept = cmd
            continue

        dist = math.hypot(cmd.x - last_kept.x, cmd.y - last_kept.y)
        if dist >= coarseness:
            filtered.append(cmd)
            last_kept = cmd

    return filtered


class CommandInterpreter(ABC):
    """Abstract interface between SGNN orchestrator and robot low-level control."""

    @abstractmethod
    def push_commands(
        self,
        robot_id: int,
        commands: Sequence[WaypointCommand],
        replace: bool = True,
    ) -> None:
        """Push a sequence of WaypointCommands to a robot's execution queue."""

    @abstractmethod
    def clear(self, robot_id: int) -> None:
        """Clear all queued commands for a robot."""

    @abstractmethod
    def get_queue(self, robot_id: int) -> List[WaypointCommand]:
        """Return a snapshot of the robot's pending command queue."""

    @abstractmethod
    def step(self, dt: float) -> Dict[int, RobotState]:
        """Advance low-level execution by dt seconds and return robot states."""

    @abstractmethod
    def get_states(self) -> Dict[int, RobotState]:
        """Return current robot states without advancing time."""


class DotInterpreter(CommandInterpreter):
    """Holonomic 2D circle interpreter on WorldMap (no diff-drive/slippage).

    Features:
    - Fixed robot radius (default 0.20 m) and max speed (default 0.55 m/s)
    - Wall/rack collision blocking with axis-aligned sliding
    - Soft robot-robot separation push-back and collision/near-miss counters
    - Callback hooks for LOAD/UNLOAD execution in the warehouse simulator
    """

    def __init__(
        self,
        world_map: WorldMap,
        robot_positions: Sequence[Tuple[float, float]],
        radius: float = 0.16,
        max_speed: float = 0.55,
        arrival_tol: float = 0.14,
        near_miss_margin: float = 0.08,
        on_load: Optional[Callable[[int, WaypointCommand], Optional[Tuple[str, str]]]] = None,
        on_unload: Optional[Callable[[int, WaypointCommand, Optional[str], Optional[str]], bool]] = None,
    ):
        self.world_map = world_map
        self.radius = radius
        self.max_speed = max_speed
        self.arrival_tol = arrival_tol
        self.near_miss_margin = near_miss_margin
        self.on_load = on_load
        self.on_unload = on_unload

        self.num_robots = len(robot_positions)
        self.states: Dict[int, RobotState] = {
            rid: RobotState(robot_id=rid, x=float(pos[0]), y=float(pos[1]))
            for rid, pos in enumerate(robot_positions)
        }
        self.queues: Dict[int, Deque[WaypointCommand]] = {
            rid: deque() for rid in range(self.num_robots)
        }

        self.step_collisions: int = 0
        self.step_contact_events: int = 0
        self.step_near_misses: int = 0
        self.step_blocked: int = 0
        self.total_collisions: int = 0
        self.total_contact_events: int = 0
        self.total_near_misses: int = 0
        self.total_blocked_steps: int = 0
        self._active_contact_pairs: set[Tuple[int, int]] = set()

    def reset(self, robot_positions: Sequence[Tuple[float, float]]) -> None:
        self.num_robots = len(robot_positions)
        self.states = {
            rid: RobotState(robot_id=rid, x=float(pos[0]), y=float(pos[1]))
            for rid, pos in enumerate(robot_positions)
        }
        self.queues = {rid: deque() for rid in range(self.num_robots)}
        self.step_collisions = 0
        self.step_contact_events = 0
        self.step_near_misses = 0
        self.step_blocked = 0
        self.total_collisions = 0
        self.total_contact_events = 0
        self.total_near_misses = 0
        self.total_blocked_steps = 0
        self._active_contact_pairs = set()

    def push_commands(
        self,
        robot_id: int,
        commands: Sequence[WaypointCommand],
        replace: bool = True,
    ) -> None:
        if robot_id not in self.queues:
            raise KeyError(f"Unknown robot_id: {robot_id}")
        q = self.queues[robot_id]
        if replace:
            q.clear()
        for cmd in commands:
            q.append(cmd)
        self.states[robot_id].queue_len = len(q)
        self.states[robot_id].active_command = q[0] if q else None

    def clear(self, robot_id: int) -> None:
        if robot_id in self.queues:
            self.queues[robot_id].clear()
            st = self.states[robot_id]
            st.queue_len = 0
            st.active_command = None
            st.vx = 0.0
            st.vy = 0.0
            st.status = "IDLE"

    def get_queue(self, robot_id: int) -> List[WaypointCommand]:
        return list(self.queues[robot_id])

    def get_states(self) -> Dict[int, RobotState]:
        return self.states

    def _move_with_map_collision(
        self, x: float, y: float, dx: float, dy: float
    ) -> Tuple[float, float, bool]:
        """Attempt (x+dx, y+dy); slide along axes if blocked by map obstacles."""
        nx, ny = x + dx, y + dy
        if self.world_map.is_point_free(nx, ny, margin=self.radius):
            return (nx, ny, False)

        # Try X-axis slide
        if abs(dx) > 1e-6 and self.world_map.is_point_free(x + dx, y, margin=self.radius):
            return (x + dx, y, True)

        # Try Y-axis slide
        if abs(dy) > 1e-6 and self.world_map.is_point_free(x, y + dy, margin=self.radius):
            return (x, y + dy, True)

        return (x, y, True)

    def _resolve_robot_collisions(self) -> None:
        """Apply soft separation between overlapping robot circles."""
        self.step_collisions = 0
        self.step_contact_events = 0
        self.step_near_misses = 0
        min_dist = 2.0 * self.radius
        near_dist = min_dist + self.near_miss_margin
        cur_contact_pairs: set[Tuple[int, int]] = set()

        for i in range(self.num_robots):
            si = self.states[i]
            for j in range(i + 1, self.num_robots):
                sj = self.states[j]
                dx = sj.x - si.x
                dy = sj.y - si.y
                dist = math.hypot(dx, dy)

                if dist < min_dist:
                    pair = (i, j)
                    cur_contact_pairs.add(pair)
                    self.step_collisions += 1
                    self.total_collisions += 1
                    if pair not in self._active_contact_pairs:
                        self.step_contact_events += 1
                        self.total_contact_events += 1
                    overlap = min_dist - dist
                    if dist < 1e-6:
                        ux, uy = 1.0, 0.0
                    else:
                        ux, uy = dx / dist, dy / dist
                    half_push = 0.5 * overlap
                    nx_i, ny_i, _ = self._move_with_map_collision(
                        si.x, si.y, -ux * half_push, -uy * half_push
                    )
                    nx_j, ny_j, _ = self._move_with_map_collision(
                        sj.x, sj.y, ux * half_push, uy * half_push
                    )
                    si.x, si.y = nx_i, ny_i
                    sj.x, sj.y = nx_j, ny_j
                elif dist < near_dist:
                    self.step_near_misses += 1
                    self.total_near_misses += 1

        self._active_contact_pairs = cur_contact_pairs

    def step(self, dt: float) -> Dict[int, RobotState]:
        self.step_blocked = 0
        for rid in range(self.num_robots):
            st = self.states[rid]
            q = self.queues[rid]

            if not q:
                st.vx = 0.0
                st.vy = 0.0
                st.active_command = None
                st.queue_len = 0
                st.status = "IDLE"
                continue

            cmd = q[0]
            st.active_command = cmd
            dx = cmd.x - st.x
            dy = cmd.y - st.y
            dist = math.hypot(dx, dy)

            if dist <= self.arrival_tol:
                # Reached waypoint; execute action if LOAD/UNLOAD
                st.vx = 0.0
                st.vy = 0.0
                if cmd.action == "LOAD":
                    if self.on_load is not None:
                        loaded = self.on_load(rid, cmd)
                        if loaded is not None:
                            st.carrying, st.carrying_uid = loaded
                    st.status = "LOADED"
                elif cmd.action == "UNLOAD":
                    if self.on_unload is not None:
                        ok = self.on_unload(rid, cmd, st.carrying, st.carrying_uid)
                        if ok:
                            st.carrying = None
                            st.carrying_uid = None
                    else:
                        st.carrying = None
                        st.carrying_uid = None
                    st.status = "UNLOADED"
                else:
                    st.status = "MOVING"

                q.popleft()
                st.queue_len = len(q)
                st.active_command = q[0] if q else None
                continue

            # Holonomic step toward (cmd.x, cmd.y)
            speed = min(self.max_speed, max(0.05, cmd.speed_hint * self.max_speed))
            step_dist = min(dist, speed * dt)
            ux, uy = dx / dist, dy / dist
            mx, my = ux * step_dist, uy * step_dist

            nx, ny, blocked = self._move_with_map_collision(st.x, st.y, mx, my)
            st.vx = (nx - st.x) / max(dt, 1e-6)
            st.vy = (ny - st.y) / max(dt, 1e-6)
            st.x, st.y = nx, ny
            is_stuck = blocked and math.hypot(st.vx, st.vy) < 1e-3
            st.status = "BLOCKED" if is_stuck else "MOVING"
            if is_stuck:
                self.step_blocked += 1
                self.total_blocked_steps += 1
            st.queue_len = len(q)

        self._resolve_robot_collisions()
        return self.states


class ROS2Interpreter(CommandInterpreter):
    """Modular ROS 2 Jazzy stub implementing CommandInterpreter.

    Translates WaypointCommand queues into structured ROS 2 goal payloads
    (ready to wire to rclpy NavigateToPose / Load / Unload action clients).
    """

    def __init__(self, num_robots: int, namespace_prefix: str = "/robot"):
        self.num_robots = num_robots
        self.namespace_prefix = namespace_prefix
        self.queues: Dict[int, Deque[WaypointCommand]] = {
            rid: deque() for rid in range(num_robots)
        }
        self.states: Dict[int, RobotState] = {
            rid: RobotState(robot_id=rid, x=0.0, y=0.0) for rid in range(num_robots)
        }
        self.emitted_ros_goals: List[Dict[str, object]] = []

    def push_commands(
        self,
        robot_id: int,
        commands: Sequence[WaypointCommand],
        replace: bool = True,
    ) -> None:
        q = self.queues[robot_id]
        if replace:
            q.clear()
        for cmd in commands:
            q.append(cmd)
            self.emitted_ros_goals.append(
                {
                    "topic": f"{self.namespace_prefix}_{robot_id}/navigate_to_pose",
                    "x": cmd.x,
                    "y": cmd.y,
                    "action": cmd.action,
                    "speed_hint": cmd.speed_hint,
                    "item_uid": cmd.item_uid,
                    "location_id": cmd.location_id,
                }
            )
        self.states[robot_id].queue_len = len(q)
        self.states[robot_id].active_command = q[0] if q else None

    def clear(self, robot_id: int) -> None:
        self.queues[robot_id].clear()
        self.states[robot_id].queue_len = 0
        self.states[robot_id].active_command = None

    def get_queue(self, robot_id: int) -> List[WaypointCommand]:
        return list(self.queues[robot_id])

    def step(self, dt: float) -> Dict[int, RobotState]:
        # In live ROS 2 deployment, states are updated from /odom & action feedback.
        return self.states

    def get_states(self) -> Dict[int, RobotState]:
        return self.states
