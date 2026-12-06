"""Greedy baseline and Deadline/DC-aware Hungarian Teacher for v0.5 JTI Pipera.

- GreedyDotOrchestrator: myopic nearest-bay baseline
- HungarianTeacherOrchestrator: global linear_sum_assignment minimizing
  travel_time(robot -> bay -> intake) + w_dc * dc_load - w_urg * wave2_deadline_urgency
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .batch_queue import BatchItem
from .command_interpreter import RobotState, WaypointCommand

if TYPE_CHECKING:
    from .dot_sim import DotWarehouseSim


def build_task_waypoints(
    sim: "DotWarehouseSim",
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

    def step_orchestrate(self, sim: "DotWarehouseSim", dt_k: float = 0.1) -> None:
        states = sim.interpreter.get_states()
        pending = sim.batch_queue.get_pending_items()
        if not pending:
            return

        wm = sim.world_map
        controller = getattr(sim, "controller", None)
        claimed_uids = set()

        for rid, st in states.items():
            if st.carrying is not None or st.queue_len > 0:
                continue
            if controller is not None and not controller.is_available_for_task(rid):
                continue

            best_cost = float("inf")
            best_item: Optional[BatchItem] = None
            best_bay: Optional[str] = None

            for item in pending:
                if item.status != "PENDING" or not item.released or item.item_uid in claimed_uids:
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
                claimed_uids.add(best_item.item_uid)
                if hasattr(sim, "assign_task") and controller is not None:
                    sim.assign_task(rid, best_item.item_uid, best_bay, best_item.at_location)
                else:
                    cmds = build_task_waypoints(
                        sim, rid, (st.x, st.y), best_bay, best_item, carrying=None
                    )
                    sim.assign_task_and_waypoints(rid, best_item.item_uid, best_bay, cmds)


class HungarianTeacherOrchestrator:
    """Global-assignment teacher using scipy.optimize.linear_sum_assignment.

    Minimizes:
        travel_time(robot -> bay -> intake) + w_dc * dc_load - w_urg * wave2_deadline_urgency
    """

    def __init__(
        self,
        max_pending_consider: int = 12,
        w_dc: float = 3.0,
        w_urg: float = 15.0,
    ):
        self.max_pending_consider = max_pending_consider
        self.w_dc = w_dc
        self.w_urg = w_urg

    def compute_assignment(
        self, sim: "DotWarehouseSim"
    ) -> Dict[int, Tuple[BatchItem, str]]:
        """Compute optimal (item, bay_id) for each idle, non-charging robot."""
        states = sim.interpreter.get_states()
        wm = sim.world_map
        controller = getattr(sim, "controller", None)

        free_robots: List[RobotState] = []
        for rid in sorted(states.keys()):
            st = states[rid]
            if st.carrying is not None or st.queue_len > 0:
                continue
            if controller is not None and not controller.is_available_for_task(rid):
                continue
            free_robots.append(st)

        if not free_robots:
            return {}

        # Candidate items: released PENDING items (up to max_pending_consider)
        candidate_items: List[BatchItem] = []
        for batch in sim.batch_queue.batches:
            if batch.is_completed:
                continue
            for item in batch.items:
                if item.status == "PENDING" and item.released:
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

        dc_occ = controller.dc_occupancy() if controller is not None else 0
        dc_load = min(dc_occ / 2.0, 1.0)
        speed = max(sim.max_speed, 1e-3)

        for i, rst in enumerate(free_robots):
            rpos = (rst.x, rst.y)
            for j, item in enumerate(candidate_items):
                bays = sim.inventory.find_bays_for_item(item.item)
                if not bays:
                    continue

                deliv_pos = wm.get_node_pos(item.at_location)
                # Wave 2 deadline urgency in [0, 2]
                urg = 0.0
                if item.deadline_time is not None:
                    slack = item.deadline_time - sim.sim_time
                    urg = max(0.0, min(2.0, 1.0 - slack / 30.0))
                if item.wave == 2:
                    urg += 0.6

                best_c = float("inf")
                best_b: Optional[str] = None
                for bay_id in bays:
                    bay_pos = wm.get_node_pos(bay_id)
                    travel_t = (
                        wm.path_length(rpos, bay_pos) + wm.path_length(bay_pos, deliv_pos)
                    ) / speed
                    c = travel_t + self.w_dc * dc_load - self.w_urg * urg
                    if c < best_c:
                        best_c = c
                        best_b = bay_id

                if best_b is not None:
                    cost_matrix[i, j] = best_c
                    best_bay_matrix[i][j] = best_b

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        assignments: Dict[int, Tuple[BatchItem, str]] = {}
        for r_idx, c_idx in zip(row_ind, col_ind):
            if cost_matrix[r_idx, c_idx] >= 1e5:
                continue
            rst = free_robots[r_idx]
            item = candidate_items[c_idx]
            bay_id = best_bay_matrix[r_idx][c_idx]
            if bay_id is not None:
                assignments[rst.robot_id] = (item, bay_id)

        return assignments

    def step_orchestrate(self, sim: "DotWarehouseSim", dt_k: float = 0.1) -> None:
        assignments = self.compute_assignment(sim)
        if not assignments:
            return

        controller = getattr(sim, "controller", None)
        states = sim.interpreter.get_states()
        for rid, (item, bay_id) in assignments.items():
            if hasattr(sim, "assign_task") and controller is not None:
                sim.assign_task(rid, item.item_uid, bay_id, item.at_location)
            else:
                st = states[rid]
                cmds = build_task_waypoints(
                    sim, rid, (st.x, st.y), bay_id, item, carrying=None
                )
                sim.assign_task_and_waypoints(rid, item.item_uid, bay_id, cmds)
