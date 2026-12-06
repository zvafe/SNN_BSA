"""Greedy Orchestration Algorithm with charging dock return and station waiting lines."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .batch_queue import BatchItem, BatchQueue
from .inventory import StorageInventory
from .khepera4 import Khepera4Robot
from .world_map import WorldMap


class RobotTaskState(str, Enum):
    DOCKED = "DOCKED"
    IDLE = "IDLE"
    RETURNING_TO_DOCK = "RETURNING_TO_DOCK"
    MOVING_TO_BAY = "MOVING_TO_BAY"
    LOADING = "LOADING"
    MOVING_TO_STATION = "MOVING_TO_STATION"
    WAITING_IN_LINE = "WAITING_IN_LINE"
    UNLOADING = "UNLOADING"


@dataclass
class RobotAssignment:
    state: RobotTaskState = RobotTaskState.DOCKED
    dock_id: Optional[str] = None
    batch_item: Optional[BatchItem] = None
    source_bay: Optional[str] = None
    target_station: Optional[str] = None
    reservation_id: Optional[str] = None
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    dwell_timer: float = 0.0


class GreedyOrchestrator:
    """Assigns the closest available robot to each product bay and manages station queues."""

    def __init__(
        self,
        world_map: WorldMap,
        inventory: StorageInventory,
        batch_queue: BatchQueue,
        queue_spacing: float = 0.24,  # 0.14m robot diameter + 0.10m (10cm) gap
        dwell_time: float = 0.4,
        strict_fifo_batch: bool = False,
    ):
        self.world_map = world_map
        self.inventory = inventory
        self.batch_queue = batch_queue
        self.queue_spacing = queue_spacing
        self.dwell_time = dwell_time
        self.strict_fifo_batch = strict_fifo_batch

        self.assignments: Dict[str, RobotAssignment] = {}
        self.dock_occupants: Dict[str, Optional[str]] = {
            dock_id: None for dock_id in self.world_map.get_charging_docks()
        }
        self.station_queues: Dict[str, List[str]] = {
            st_id: [] for st_id in self.world_map.get_delivery_stations()
        }

        self.completed_deliveries: int = 0
        self.assignment_history: List[dict] = []

    def register_robot_on_dock(self, robot_id: str, dock_id: str) -> None:
        self.dock_occupants[dock_id] = robot_id
        self.assignments[robot_id] = RobotAssignment(
            state=RobotTaskState.DOCKED,
            dock_id=dock_id,
        )

    def register_robot_return_to_dock(self, robot: Khepera4Robot) -> Optional[str]:
        """Assign a randomly spawned robot the main task: return to an empty charging dock."""
        dock_id = self._claim_nearest_empty_dock(robot)
        if dock_id is None:
            self.assignments[robot.robot_id] = RobotAssignment(state=RobotTaskState.IDLE)
            return None

        dock_pos = self.world_map.get_node_pos(dock_id)
        path = self.world_map.plan_path(robot.pos, dock_pos)
        self.assignments[robot.robot_id] = RobotAssignment(
            state=RobotTaskState.RETURNING_TO_DOCK,
            dock_id=dock_id,
            waypoints=path,
        )
        return dock_id

    def _claim_nearest_empty_dock(self, robot: Khepera4Robot) -> Optional[str]:
        empty_docks = [d for d, occ in self.dock_occupants.items() if occ is None]
        if not empty_docks:
            return None
        best_dock = min(
            empty_docks,
            key=lambda d: math.hypot(
                self.world_map.get_node_pos(d)[0] - robot.x,
                self.world_map.get_node_pos(d)[1] - robot.y,
            ),
        )
        self.dock_occupants[best_dock] = robot.robot_id
        return best_dock

    def _release_dock(self, robot_id: str) -> None:
        a = self.assignments.get(robot_id)
        if a and a.dock_id and self.dock_occupants.get(a.dock_id) == robot_id:
            self.dock_occupants[a.dock_id] = None
            a.dock_id = None

    def get_station_slot_position(self, station_id: str, slot_index: int) -> Tuple[float, float]:
        """Compute waiting line slot position keeping robots spaced apart."""
        sx, sy = self.world_map.get_node_pos(station_id)
        if slot_index <= 0:
            return (sx, sy)
        # Line up northward from the south intake bay; wrap sideways if needed
        y_pos = sy + slot_index * self.queue_spacing
        if y_pos <= 2.15:
            return (sx, y_pos)
        overflow = slot_index - int((2.15 - sy) / self.queue_spacing)
        return (max(0.4, sx - overflow * self.queue_spacing), 2.15)

    def _join_station_queue(self, robot_id: str, station_id: str) -> int:
        q = self.station_queues.setdefault(station_id, [])
        if robot_id not in q:
            q.append(robot_id)
        return q.index(robot_id)

    def _leave_station_queue(self, robot_id: str, station_id: str) -> None:
        q = self.station_queues.get(station_id, [])
        if robot_id in q:
            q.remove(robot_id)

    def dispatch(self, robots: Dict[str, Khepera4Robot], sim_time: float) -> None:
        """Greedy dispatch: closest available robot to product bay gets the task."""
        available_robots = [
            r
            for rid, r in robots.items()
            if self.assignments[rid].state
            in (
                RobotTaskState.DOCKED,
                RobotTaskState.IDLE,
                RobotTaskState.RETURNING_TO_DOCK,
            )
        ]
        if not available_robots:
            return

        pending_items = self.batch_queue.get_pending_items(
            strict_fifo_batch=self.strict_fifo_batch
        )
        if not pending_items:
            return

        # Track bays currently occupied or targeted
        busy_bays = {
            a.source_bay
            for a in self.assignments.values()
            if a.source_bay and a.state in (RobotTaskState.MOVING_TO_BAY, RobotTaskState.LOADING)
        }

        for item in pending_items:
            if not available_robots:
                break

            candidate_bays = self.inventory.find_bays_for_item(item.item)
            if not candidate_bays:
                continue

            free_bays = [b for b in candidate_bays if b not in busy_bays]
            search_bays = free_bays if free_bays else candidate_bays

            best_robot: Optional[Khepera4Robot] = None
            best_bay: Optional[str] = None
            best_dist = float("inf")

            for bay_id in search_bays:
                bay_pos = self.world_map.get_node_pos(bay_id)
                for robot in available_robots:
                    dist = self.world_map.path_length(robot.pos, bay_pos)
                    if dist < best_dist:
                        best_dist = dist
                        best_robot = robot
                        best_bay = bay_id

            if best_robot is None or best_bay is None:
                continue

            res_id = f"res_{item.item_uid}_{best_robot.robot_id}"
            if not self.inventory.reserve(res_id, best_bay, qty=1):
                continue

            self._release_dock(best_robot.robot_id)
            item.status = "ASSIGNED"
            item.assigned_robot = best_robot.robot_id
            item.source_bay = best_bay
            busy_bays.add(best_bay)

            bay_pos = self.world_map.get_node_pos(best_bay)
            if best_robot.y < 1.10:
                # Exiting an intake bay: route around any waiting line via right-side exit lane
                nearest_st = min(
                    self.world_map.get_delivery_stations().keys(),
                    key=lambda s: abs(self.world_map.get_node_pos(s)[0] - best_robot.x),
                )
                path = self._plan_from_intake_exit(nearest_st, bay_pos)
            else:
                path = self.world_map.plan_path(best_robot.pos, bay_pos)

            self.assignments[best_robot.robot_id] = RobotAssignment(
                state=RobotTaskState.MOVING_TO_BAY,
                batch_item=item,
                source_bay=best_bay,
                target_station=item.at_location,
                reservation_id=res_id,
                waypoints=path,
            )
            self.assignment_history.append(
                {
                    "time": sim_time,
                    "robot_id": best_robot.robot_id,
                    "item": item.item,
                    "bay": best_bay,
                    "station": item.at_location,
                    "distance_m": round(best_dist, 3),
                }
            )
            available_robots.remove(best_robot)

    def _plan_from_intake_exit(
        self, station_id: str, goal_pos: Tuple[float, float]
    ) -> List[Tuple[float, float]]:
        sx, sy = self.world_map.get_node_pos(station_id)
        exit_wp = (sx + 0.38, sy + 0.35)
        corridor_wp = (sx + 0.45, 1.50)
        downstream_x = 3.00 if sx < 2.0 else 3.60
        downstream_wp = (downstream_x, 1.50)
        return [exit_wp, corridor_wp, downstream_wp] + self.world_map.plan_path(
            downstream_wp, goal_pos
        )

    def _is_bay_physically_occupied(self, bay_id: str, exclude_robot_id: str, robots: Dict[str, Khepera4Robot]) -> bool:
        bx, by = self.world_map.get_node_pos(bay_id)
        for other_id, other in robots.items():
            if other_id == exclude_robot_id:
                continue
            if abs(other.x - bx) < 0.50 and other.y > 4.60:
                return True
        return False

    def update(self, robots: Dict[str, Khepera4Robot], dt: float, sim_time: float) -> None:
        """Advance state machines, waiting lines, and motion commands for all robots."""
        self.dispatch(robots, sim_time)
        robot_list = list(robots.values())

        for rid, robot in robots.items():
            a = self.assignments[rid]
            us = robot.sense_front_ultrasonic(self.world_map, robot_list)

            # Handle dwell states (LOADING / UNLOADING)
            if a.state == RobotTaskState.LOADING:
                a.dwell_timer -= dt
                robot.step(0.0, 0.0, dt, self.world_map, robot_list)
                if a.dwell_timer <= 0.0:
                    if a.reservation_id:
                        self.inventory.commit_pickup(a.reservation_id)
                    assert a.target_station is not None
                    st_pos = self.world_map.get_node_pos(a.target_station)
                    a.waypoints = self.world_map.plan_path(robot.pos, st_pos)
                    a.state = RobotTaskState.MOVING_TO_STATION
                continue

            if a.state == RobotTaskState.UNLOADING:
                a.dwell_timer -= dt
                robot.step(0.0, 0.0, dt, self.world_map, robot_list)
                if a.dwell_timer <= 0.0:
                    if a.batch_item:
                        a.batch_item.status = "COMPLETED"
                    exited_station = a.target_station
                    if exited_station:
                        self._leave_station_queue(rid, exited_station)
                    self.completed_deliveries += 1

                    # Reset and either get dispatched next tick or return to an empty dock
                    a.batch_item = None
                    a.source_bay = None
                    a.target_station = None
                    a.reservation_id = None
                    a.state = RobotTaskState.IDLE

                    # If no pending items remain, return to an empty charging dock
                    if not self.batch_queue.get_pending_items(self.strict_fifo_batch):
                        dock_id = self.register_robot_return_to_dock(robot)
                        if exited_station and dock_id:
                            dock_pos = self.world_map.get_node_pos(dock_id)
                            self.assignments[rid].waypoints = self._plan_from_intake_exit(
                                exited_station, dock_pos
                            )
                continue

            if a.state in (RobotTaskState.DOCKED, RobotTaskState.IDLE):
                robot.step(0.0, 0.0, dt, self.world_map, robot_list)
                continue

            # Yield at corridor before entering an occupied storage bay spur
            if a.state == RobotTaskState.MOVING_TO_BAY and a.source_bay:
                bx, _ = self.world_map.get_node_pos(a.source_bay)
                if abs(robot.x - bx) < 0.55 and 4.35 <= robot.y <= 4.70:
                    if self._is_bay_physically_occupied(a.source_bay, rid, robots):
                        robot.step(0.0, 0.0, dt, self.world_map, robot_list)
                        continue

            # Yield when merging from an intake bay into busy South Corridor traffic
            if robot.y < 1.35 and a.waypoints and a.waypoints[0][1] > robot.y + 0.10:
                merge_x = a.waypoints[0][0]
                corridor_busy = any(
                    other_id != rid
                    and 1.35 <= other.y <= 1.68
                    and (merge_x - 0.55) <= other.x <= (merge_x + 0.25)
                    for other_id, other in robots.items()
                )
                if corridor_busy:
                    robot.step(0.0, 0.0, dt, self.world_map, robot_list)
                    continue

            # Join station queue upon approaching within 1.25m of the delivery station
            if a.state in (RobotTaskState.MOVING_TO_STATION, RobotTaskState.WAITING_IN_LINE):
                assert a.target_station is not None
                st_pos = self.world_map.get_node_pos(a.target_station)
                dist_to_station = math.hypot(robot.x - st_pos[0], robot.y - st_pos[1])
                q = self.station_queues.get(a.target_station, [])
                if rid in q or dist_to_station <= 1.25:
                    slot_idx = q.index(rid) if rid in q else self._join_station_queue(rid, a.target_station)
                    slot_pos = self.get_station_slot_position(a.target_station, slot_idx)

                    if not a.waypoints or math.hypot(a.waypoints[-1][0] - slot_pos[0], a.waypoints[-1][1] - slot_pos[1]) > 0.04:
                        if len(a.waypoints) <= 1 and self.world_map.is_segment_free(robot.pos, slot_pos, margin=0.07):
                            a.waypoints = [slot_pos]
                        else:
                            a.waypoints = self.world_map.plan_path(robot.pos, slot_pos)

            # Follow waypoints
            if a.waypoints:
                target = a.waypoints[0]
                dist = math.hypot(target[0] - robot.x, target[1] - robot.y)
                tol = 0.08 if len(a.waypoints) == 1 else 0.12
                if dist < tol:
                    a.waypoints.pop(0)

            if not a.waypoints:
                # Arrived at destination for current state
                if a.state == RobotTaskState.RETURNING_TO_DOCK:
                    a.state = RobotTaskState.DOCKED
                elif a.state == RobotTaskState.MOVING_TO_BAY:
                    a.state = RobotTaskState.LOADING
                    a.dwell_timer = self.dwell_time
                elif a.state in (RobotTaskState.MOVING_TO_STATION, RobotTaskState.WAITING_IN_LINE):
                    assert a.target_station is not None
                    q = self.station_queues.get(a.target_station, [])
                    slot_idx = q.index(rid) if rid in q else 0
                    if slot_idx == 0:
                        a.state = RobotTaskState.UNLOADING
                        a.dwell_timer = self.dwell_time
                    else:
                        a.state = RobotTaskState.WAITING_IN_LINE
                robot.step(0.0, 0.0, dt, self.world_map, robot_list)
                continue

            # Compute differential-drive velocity command
            cmd_v, cmd_w = robot.compute_velocity_command(
                target=a.waypoints[0],
                other_robots=robot_list,
                ultrasonic=us,
                min_robot_clearance=max(0.20, self.queue_spacing - 0.02),
            )
            robot.step(cmd_v, cmd_w, dt, self.world_map, robot_list)
