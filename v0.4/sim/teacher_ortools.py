"""Greedy baseline and Hungarian global-assignment teacher for v0.4.

Both orchestrators emit WaypointCommand streams into DotWarehouseSim:
- GreedyDotOrchestrator: myopic nearest-robot assignment (baseline)
- HungarianTeacherOrchestrator: global linear_sum_assignment on topological
  path lengths + congestion-aware waypoint generation (Stage 1 BC teacher)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .batch_queue import BatchItem
from .command_interpreter import RobotState, WaypointCommand
from .dot_sim import DotWarehouseSim


def build_task_waypoints(
    sim: DotWarehouseSim,
    robot_id: int,
    robot_pos: Tuple[float, float],
    source_bay: str,
    item: BatchItem,
    carrying: Optional[str] = None,
) -> List[WaypointCommand]:
    """Build MOVE -> LOAD -> MOVE -> UNLOAD WaypointCommand sequence."""
    wm = sim.world_map
    deliv_pos = wm.get_node_pos(item.at_location)
    commands: List[WaypointCommand] = []

    if carrying is None:
        bay_pos = wm.get_node_pos(source_bay)
        to_bay = wm.plan_path(robot_pos, bay_pos, margin=sim.robot_radius * 0.5)
        for idx, (wx, wy) in enumerate(to_bay):
            is_last = idx == len(to_bay) - 1
            commands.append(
                WaypointCommand(
                    robot_id=robot_id,
                    x=wx,
                    y=wy,
                    action="LOAD" if is_last else "MOVE",
                    item_uid=item.item_uid if is_last else None,
                    location_id=source_bay if is_last else None,
                )
            )
        start_for_deliv = bay_pos
    else:
        start_for_deliv = robot_pos

    to_deliv = wm.plan_path(start_for_deliv, deliv_pos, margin=sim.robot_radius * 0.5)
    for idx, (wx, wy) in enumerate(to_deliv):
        is_last = idx == len(to_deliv) - 1
        commands.append(
            WaypointCommand(
                robot_id=robot_id,
                x=wx,
                y=wy,
                action="UNLOAD" if is_last else "MOVE",
                item_uid=item.item_uid if is_last else None,
                location_id=item.at_location if is_last else None,
            )
        )

    return commands


class GreedyDotOrchestrator:
    """Myopic baseline: assigns each idle robot to its nearest pending item."""

    def step_orchestrate(self, sim: DotWarehouseSim) -> None:
        states = sim.interpreter.get_states()
        pending = sim.batch_queue.get_pending_items()
        if not pending:
            return

        wm = sim.world_map
        for rid, st in states.items():
            if st.carrying is not None or st.queue_len > 0:
                continue

            best_cost = float("inf")
            best_item: Optional[BatchItem] = None
            best_bay: Optional[str] = None

            for item in pending:
                if item.status != "PENDING":
                    continue
                bays = sim.inventory.find_bays_for_item(item.item)
                for bay_id in bays:
                    bay_pos = wm.get_node_pos(bay_id)
                    cost = math.hypot(bay_pos[0] - st.x, bay_pos[1] - st.y)
                    if cost < best_cost:
                        best_cost = cost
                        best_item = item
                        best_bay = bay_id

            if best_item is not None and best_bay is not None:
                cmds = build_task_waypoints(
                    sim, rid, (st.x, st.y), best_bay, best_item, carrying=None
                )
                sim.assign_task_and_waypoints(rid, best_item.item_uid, best_bay, cmds)


class HungarianTeacherOrchestrator:
    """Global-assignment teacher using scipy.optimize.linear_sum_assignment.

    Computes topological path_length(robot -> bay -> station) for all
    unloaded robots against top-K pending items and solves the global minimum
    makespan/cost matching. Supports preemption of unloaded robots.
    """

    def __init__(self, max_pending_consider: int = 12):
        self.max_pending_consider = max_pending_consider

    def compute_assignment(
        self, sim: DotWarehouseSim
    ) -> Dict[int, Tuple[BatchItem, str, List[WaypointCommand]]]:
        """Compute optimal (item, bay, waypoints) for each unloaded robot."""
        states = sim.interpreter.get_states()
        wm = sim.world_map

        # Unloaded robots can be assigned or preempted
        free_robots: List[RobotState] = [
            st for st in states.values() if st.carrying is None
        ]
        if not free_robots:
            return {}

        # Candidate items: PENDING + currently ASSIGNED to unloaded robots
        candidate_items: List[BatchItem] = []
        for batch in sim.batch_queue.batches:
            if batch.is_completed:
                continue
            for item in batch.items:
                if item.status == "PENDING":
                    candidate_items.append(item)
                elif item.status == "ASSIGNED":
                    # Include if assigned robot is unloaded (preemptible)
                    assigned_rid = None
                    if item.assigned_robot and item.assigned_robot.startswith("robot_"):
                        assigned_rid = int(item.assigned_robot.split("_")[1])
                    if assigned_rid is not None and states[assigned_rid].carrying is None:
                        candidate_items.append(item)
                if len(candidate_items) >= self.max_pending_consider:
                    break
            if len(candidate_items) >= self.max_pending_consider:
                break

        if not candidate_items:
            return {}

        n_r = len(free_robots)
        n_t = len(candidate_items)
        cost_matrix = np.full((n_r, n_t), 1e6, dtype=np.float64)
        best_bay_matrix: List[List[Optional[str]]] = [[None] * n_t for _ in range(n_r)]

        for i, rst in enumerate(free_robots):
            rpos = (rst.x, rst.y)
            cur_uid = sim.robot_assigned_uid.get(rst.robot_id)
            for j, item in enumerate(candidate_items):
                bays = sim.inventory.find_bays_for_item(item.item)
                # If item is currently reserved by this robot, include its source_bay
                if item.item_uid == cur_uid and item.source_bay and item.source_bay not in bays:
                    bays = [item.source_bay] + bays
                if not bays:
                    continue

                deliv_pos = wm.get_node_pos(item.at_location)
                best_c = float("inf")
                best_b: Optional[str] = None
                for bay_id in bays:
                    bay_pos = wm.get_node_pos(bay_id)
                    c = wm.path_length(rpos, bay_pos) + wm.path_length(bay_pos, deliv_pos)
                    # Small hysteresis bonus to avoid unnecessary thrashing
                    if item.item_uid == cur_uid:
                        c -= 0.25
                    if c < best_c:
                        best_c = c
                        best_b = bay_id
                if best_b is not None:
                    cost_matrix[i, j] = best_c
                    best_bay_matrix[i][j] = best_b

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assignments: Dict[int, Tuple[BatchItem, str, List[WaypointCommand]]] = {}
        for r_idx, c_idx in zip(row_ind, col_ind):
            if cost_matrix[r_idx, c_idx] >= 1e5:
                continue
            rst = free_robots[r_idx]
            item = candidate_items[c_idx]
            bay_id = best_bay_matrix[r_idx][c_idx]
            if bay_id is None:
                continue
            cmds = build_task_waypoints(
                sim, rst.robot_id, (rst.x, rst.y), bay_id, item, carrying=None
            )
            assignments[rst.robot_id] = (item, bay_id, cmds)

        return assignments

    def step_orchestrate(self, sim: DotWarehouseSim) -> None:
        assignments = self.compute_assignment(sim)
        if not assignments:
            return

        states = sim.interpreter.get_states()

        # Release any unloaded robots whose assignment is changing to avoid reservation conflicts
        for rid, (item, _, _) in assignments.items():
            if sim.robot_assigned_uid.get(rid) != item.item_uid:
                sim._release_robot_assignment(rid)

        for rid, (item, bay_id, cmds) in assignments.items():
            already_executing = (
                sim.robot_assigned_uid.get(rid) == item.item_uid
                and states[rid].queue_len > 0
            )
            if already_executing:
                continue
            sim.assign_task_and_waypoints(rid, item.item_uid, bay_id, cmds)
