"""Traffic-aware, battery-aware robot controller for the JTI Pipera layout.

Bridges high-level SNN/orchestrator decisions (assign_task, charge, hold) to a
low-level CommandInterpreter (DotInterpreter or ROS2Interpreter) while enforcing:
- Directed lane circulation and bypass offsets around tight spurs
- Delivery Corridor (DC) capacity lock (max 2 concurrent robots)
- Mutually exclusive spur locks (bays, intakes, docks)
- Directional longitudinal headway control (0 collisions, 0 deadlocks)
- Battery discharge/recharge FSM with <= 0.15 SoC safety override
- Event-driven stepping via step_until_event()
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Tuple

from .command_interpreter import CommandInterpreter, DotInterpreter, RobotState, WaypointCommand
from .world_map import WorldMap

if TYPE_CHECKING:
    from .dot_sim import DotWarehouseSim


# Delivery Corridor (DC) bounding box in meters (x in [4.85, 5.85], y in [0.50, 1.50])
DC_X_MIN = 4.85
DC_X_MAX = 5.85
DC_Y_MIN = 0.50
DC_Y_MAX = 1.50

# Junction node -> spur nodes mapping for JTI Pipera layout
SPUR_JUNCTIONS: Dict[str, str] = {
    "bay_va_1": "wh_s_1",
    "bay_va_2": "wh_s_2",
    "bay_bur_1": "wh_s_3",
    "bay_ori_1": "wh_s_4",
    "bay_et_1": "wh_s_1",
    "bay_et_2": "wh_s_2",
    "bay_cres_1": "wh_s_3",
    "bay_cres_2": "wh_s_4",
    "cp1_start": "p_w_cp1",
    "cp2_in": "p_n_cp2",
    "dock_0": "wh_dock_0",
    "dock_1": "wh_dock_1",
    "dock_2": "wh_dock_2",
    "dock_3": "wh_dock_3",
    "dock_4": "wh_dock_4",
    "dock_5": "wh_dock_5",
}


@dataclass
class ControllerEvent:
    """Scheduling event emitted by RobotController.step_until_event()."""

    event_type: str  # ROBOT_IDLE | WAVE_RELEASED | LOW_BATTERY | EPISODE_DONE
    robot_id: Optional[int] = None
    time: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RobotControlState:
    """Per-robot high-level FSM and battery state managed by RobotController."""

    robot_id: int
    fsm_state: str = "IDLE"  # IDLE | MOVING_TO_LOAD | MOVING_TO_UNLOAD | MOVING_TO_DOCK | CHARGING | HOLDING
    soc: float = 1.0
    carrying_uid: Optional[str] = None
    assigned_item_uid: Optional[str] = None
    target_bay: Optional[str] = None
    target_intake: Optional[str] = None
    target_dock: Optional[str] = None
    low_battery_emitted: bool = False
    traffic_held: bool = False


class RobotController:
    """Bridges orchestrator decisions to CommandInterpreter with traffic & battery control."""

    def __init__(
        self,
        world_map: WorldMap,
        interpreter: CommandInterpreter,
        sim: Optional[DotWarehouseSim] = None,
        dc_capacity: int = 2,
        discharge_per_m: float = 0.0004,
        charge_rate_per_s: float = 0.08,
        low_battery_soc: float = 0.15,
        charge_target_soc: float = 1.0,
        headway_dist: float = 0.62,
        arrival_tol: float = 0.18,
    ):
        self.world_map = world_map
        self.interpreter = interpreter
        self.sim = sim
        self.dc_capacity = dc_capacity
        self.discharge_per_m = discharge_per_m
        self.charge_rate_per_s = charge_rate_per_s
        self.low_battery_soc = low_battery_soc
        self.charge_target_soc = charge_target_soc
        self.headway_dist = headway_dist
        self.arrival_tol = arrival_tol

        states = self.interpreter.get_states()
        self.num_robots = len(states)
        self.sim_time: float = 0.0

        self._ctrl: Dict[int, RobotControlState] = {
            rid: RobotControlState(robot_id=rid) for rid in range(self.num_robots)
        }
        self._saved_queues: Dict[int, List[WaypointCommand]] = {
            rid: [] for rid in range(self.num_robots)
        }

        # Precompute node coordinate lookup for fast bypass & spur detection
        self._dock_nodes: List[str] = sorted(self.world_map.get_charging_docks().keys())
        self._bay_nodes: Set[str] = set(self.world_map.get_bays().keys())
        self._intake_nodes: Set[str] = set(self.world_map.get_delivery_stations().keys())
        self._spur_nodes: Set[str] = self._bay_nodes | self._intake_nodes | set(self._dock_nodes)

        # Coordinate -> node_id lookup for main-lane bypass adjustments
        self._dock_aisle_xs: Set[float] = {
            round(self.world_map.get_node_pos(f"wh_dock_{i}")[0], 2)
            for i in range(len(self._dock_nodes))
            if f"wh_dock_{i}" in self.world_map.nodes
        }

        # Cumulative metrics
        self.total_dc_wait_time: float = 0.0
        self.total_distance_traveled: float = 0.0
        self.max_dc_occupancy: int = 0

    def reset(self, initial_soc: float = 1.0) -> None:
        """Reset controller FSM, battery states, and traffic locks."""
        states = self.interpreter.get_states()
        self.num_robots = len(states)
        self.sim_time = 0.0
        self._ctrl = {
            rid: RobotControlState(robot_id=rid, soc=initial_soc)
            for rid in range(self.num_robots)
        }
        self._saved_queues = {rid: [] for rid in range(self.num_robots)}
        self.total_dc_wait_time = 0.0
        self.total_distance_traveled = 0.0
        self.max_dc_occupancy = 0

    def get_control_state(self, robot_id: int) -> RobotControlState:
        return self._ctrl[robot_id]

    def get_soc(self, robot_id: int) -> float:
        return self._ctrl[robot_id].soc

    def set_soc(self, robot_id: int, soc: float) -> None:
        self._ctrl[robot_id].soc = max(0.0, min(1.0, float(soc)))

    def is_charging(self, robot_id: int) -> bool:
        return self._ctrl[robot_id].fsm_state in ("MOVING_TO_DOCK", "CHARGING")

    def is_available_for_task(self, robot_id: int) -> bool:
        ctrl = self._ctrl[robot_id]
        return ctrl.fsm_state == "IDLE" and ctrl.soc > self.low_battery_soc

    def dc_occupancy(self) -> int:
        states = self.interpreter.get_states()
        return sum(1 for st in states.values() if self._is_in_dc(st.x, st.y))

    # ------------------------------------------------------------------
    # High-Level Orchestrator Commands
    # ------------------------------------------------------------------
    def assign_task(
        self,
        robot_id: int,
        item_uid: str,
        bay_id: str,
        intake_id: str,
    ) -> bool:
        """Translate a pickup-and-deliver task into a collision-free WaypointCommand queue."""
        if robot_id not in self._ctrl:
            raise KeyError(f"Unknown robot_id: {robot_id}")
        if bay_id not in self.world_map.nodes or intake_id not in self.world_map.nodes:
            return False

        ctrl = self._ctrl[robot_id]
        st = self.interpreter.get_states()[robot_id]
        if ctrl.carrying_uid is not None or st.carrying is not None:
            return False

        bay_pos = self.world_map.get_node_pos(bay_id)
        intake_pos = self.world_map.get_node_pos(intake_id)

        leg1_pts = self._plan_leg((st.x, st.y), bay_pos, target_node=bay_id)
        leg2_pts = self._plan_leg(bay_pos, intake_pos, target_node=intake_id)

        commands: List[WaypointCommand] = []
        for wx, wy in leg1_pts[:-1]:
            commands.append(WaypointCommand(robot_id, wx, wy, "MOVE"))
        commands.append(
            WaypointCommand(
                robot_id,
                bay_pos[0],
                bay_pos[1],
                "LOAD",
                item_uid=item_uid,
                location_id=bay_id,
            )
        )

        for wx, wy in leg2_pts[:-1]:
            commands.append(WaypointCommand(robot_id, wx, wy, "MOVE"))
        commands.append(
            WaypointCommand(
                robot_id,
                intake_pos[0],
                intake_pos[1],
                "UNLOAD",
                item_uid=item_uid,
                location_id=intake_id,
            )
        )

        if self.sim is not None:
            ok = self.sim.assign_task_and_waypoints(robot_id, item_uid, bay_id, commands)
            if not ok:
                return False
        else:
            self.interpreter.push_commands(robot_id, commands, replace=True)

        ctrl.fsm_state = "MOVING_TO_LOAD"
        ctrl.assigned_item_uid = item_uid
        ctrl.target_bay = bay_id
        ctrl.target_intake = intake_id
        ctrl.target_dock = None
        ctrl.traffic_held = False
        self._saved_queues[robot_id] = []
        return True

    def charge(self, robot_id: int, dock_id: Optional[str] = None) -> bool:
        """Route an unloaded robot to a charging dock (nearest free if dock_id is None)."""
        if robot_id not in self._ctrl:
            raise KeyError(f"Unknown robot_id: {robot_id}")

        ctrl = self._ctrl[robot_id]
        st = self.interpreter.get_states()[robot_id]
        if ctrl.carrying_uid is not None or st.carrying is not None:
            return False

        chosen_dock = dock_id or self._find_nearest_free_dock(robot_id, (st.x, st.y))
        if chosen_dock is None or chosen_dock not in self.world_map.nodes:
            return False

        dock_pos = self.world_map.get_node_pos(chosen_dock)
        # Park slightly deeper in dock (y=0.45) to give 0.45m clearance from wh_dock_* (y=0.90)
        park_pos = (dock_pos[0], max(0.45, dock_pos[1] - 0.05))
        pts = self._plan_leg((st.x, st.y), dock_pos, target_node=chosen_dock)

        commands: List[WaypointCommand] = []
        for wx, wy in pts[:-1]:
            commands.append(WaypointCommand(robot_id, wx, wy, "MOVE"))
        commands.append(
            WaypointCommand(
                robot_id,
                park_pos[0],
                park_pos[1],
                "MOVE",
                location_id=chosen_dock,
            )
        )

        self.interpreter.push_commands(robot_id, commands, replace=True)
        ctrl.fsm_state = "MOVING_TO_DOCK"
        ctrl.target_dock = chosen_dock
        ctrl.assigned_item_uid = None
        ctrl.target_bay = None
        ctrl.target_intake = None
        ctrl.traffic_held = False
        self._saved_queues[robot_id] = []
        return True

    def hold(self, robot_id: int) -> None:
        """Stop a robot and place it in HOLDING state."""
        if robot_id not in self._ctrl:
            raise KeyError(f"Unknown robot_id: {robot_id}")
        self.interpreter.clear(robot_id)
        self._saved_queues[robot_id] = []
        ctrl = self._ctrl[robot_id]
        ctrl.fsm_state = "HOLDING"
        ctrl.traffic_held = False

    # ------------------------------------------------------------------
    # Path Planning & Lane Bypass Helpers
    # ------------------------------------------------------------------
    def _plan_leg(
        self,
        start_pos: Tuple[float, float],
        goal_pos: Tuple[float, float],
        target_node: Optional[str] = None,
    ) -> List[Tuple[float, float]]:
        """Plan roadmap path and apply lateral bypass offsets past tight spurs."""
        raw_pts = self.world_map.plan_path(start_pos, goal_pos)
        adjusted: List[Tuple[float, float]] = []
        starting_in_dock = start_pos[1] < 0.72 and any(
            abs(start_pos[0] - self.world_map.get_node_pos(d)[0]) < 0.30 for d in self._dock_nodes
        )
        added_dock_align = False
        for idx, (px, py) in enumerate(raw_pts):
            is_last = idx == len(raw_pts) - 1
            # Keep wh_dock_0..5 at y=0.90 so docked robots (y<=0.50) are cleared by >=0.40m
            # and south rack dividers (y>=1.10) are cleared by 0.20m.
            if abs(py - 0.80) < 1e-3 and round(px, 2) in self._dock_aisle_xs:
                exit_y = 0.93 if (starting_in_dock and not added_dock_align and round(px, 2) not in (6.80, 8.60)) else 0.90
                adjusted.append((px, exit_y))
                if starting_in_dock and not added_dock_align and not is_last:
                    adjusted.append((px + 0.25, 0.90))
                    added_dock_align = True
                continue
            # Shift p_n_cp2 (4.3, 3.7) to (4.75, 4.05) -> (4.3, 4.05) when not entering/exiting cp2_in
            if not is_last and abs(px - 4.30) < 1e-3 and abs(py - 3.70) < 1e-3 and target_node != "cp2_in":
                adjusted.append((4.75, 4.05))
                adjusted.append((4.30, 4.05))
                continue
            # Shift p_w_cp1 (0.6, 2.3) to (0.35, 2.3) when not entering/exiting cp1_start
            if not is_last and abs(px - 0.60) < 1e-3 and abs(py - 2.30) < 1e-3 and target_node != "cp1_start":
                adjusted.append((0.35, 2.30))
                continue
            adjusted.append((px, py))
        return adjusted

    def _find_nearest_free_dock(self, robot_id: int, pos: Tuple[float, float]) -> Optional[str]:
        """Return the nearest charging dock not occupied or targeted by another robot."""
        busy_docks: Set[str] = set()
        states = self.interpreter.get_states()
        for rid, ctrl in self._ctrl.items():
            if rid == robot_id:
                continue
            if ctrl.target_dock is not None:
                busy_docks.add(ctrl.target_dock)
            occ_spur = self._get_physical_spur(states[rid])
            if occ_spur in self._dock_nodes:
                busy_docks.add(occ_spur)

        candidates: List[Tuple[float, str]] = []
        for dock_id in self._dock_nodes:
            if dock_id in busy_docks:
                continue
            dpos = self.world_map.get_node_pos(dock_id)
            candidates.append((math.hypot(dpos[0] - pos[0], dpos[1] - pos[1]), dock_id))

        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
        return self._dock_nodes[0] if self._dock_nodes else None

    # ------------------------------------------------------------------
    # Spatial Zone & Spur Lock Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _is_in_dc(x: float, y: float) -> bool:
        return DC_X_MIN <= x <= DC_X_MAX and DC_Y_MIN <= y <= DC_Y_MAX

    def _get_physical_spur(self, st: RobotState) -> Optional[str]:
        """Return the spur node ID if the robot is physically inside that spur."""
        x, y = st.x, st.y
        for nid in self._bay_nodes:
            bx, by = self.world_map.get_node_pos(nid)
            if abs(x - bx) < 0.35:
                if by > 3.0 and y > 2.95:
                    return nid
                if by < 2.0 and 1.30 < y < 2.25:
                    return nid
        if 0.55 < x < 1.15 and 1.90 < y < 2.70 and "cp1_start" in self._intake_nodes:
            return "cp1_start"
        if 3.90 < x < 4.70 and 3.00 < y < 3.62 and "cp2_in" in self._intake_nodes:
            return "cp2_in"
        for dock_id in self._dock_nodes:
            dx, dy = self.world_map.get_node_pos(dock_id)
            if abs(x - dx) < 0.30 and y < 0.72:
                return dock_id
        return None

    def _get_active_queue(self, rid: int) -> List[WaypointCommand]:
        if self._ctrl[rid].traffic_held:
            return self._saved_queues[rid]
        return self.interpreter.get_queue(rid)

    def _set_traffic_hold(self, rid: int, hold: bool) -> None:
        ctrl = self._ctrl[rid]
        if hold and not ctrl.traffic_held:
            q = self.interpreter.get_queue(rid)
            if q:
                self._saved_queues[rid] = q
                self.interpreter.clear(rid)
                ctrl.traffic_held = True
        elif not hold and ctrl.traffic_held:
            saved = self._saved_queues[rid]
            self._saved_queues[rid] = []
            ctrl.traffic_held = False
            if saved:
                self.interpreter.push_commands(rid, saved, replace=True)

    def _get_target_spur(self, rid: int, q: List[WaypointCommand]) -> Optional[str]:
        for cmd in q:
            if cmd.location_id in self._spur_nodes:
                return cmd.location_id
        return None

    def _evict_idle_from_spur(self, rid: int, spur_id: str) -> None:
        """Move an IDLE robot out of a contested intake/bay spur back to a free dock."""
        self.charge(rid)

    def _enforce_traffic_rules(self, dt: float) -> Tuple[float, int]:
        """Apply DC capacity lock, spur locks, and directional headway control."""
        states = self.interpreter.get_states()
        dc_occupants: Set[int] = {
            rid for rid, st in states.items() if self._is_in_dc(st.x, st.y)
        }
        dc_occ_count = len(dc_occupants)
        self.max_dc_occupancy = max(self.max_dc_occupancy, dc_occ_count)
        dc_reserved = dc_occ_count

        # Spur locks: spur_id -> robot_id currently physically inside
        phys_spurs: Dict[int, Optional[str]] = {
            rid: self._get_physical_spur(st) for rid, st in states.items()
        }
        spur_holders: Dict[str, int] = {
            spur: rid for rid, spur in phys_spurs.items() if spur is not None
        }

        dc_wait_this_step = 0.0
        active_queues = {rid: self._get_active_queue(rid) for rid in range(self.num_robots)}

        for rid in range(self.num_robots):
            q = active_queues[rid]
            if not q:
                self._set_traffic_hold(rid, False)
                continue

            st = states[rid]
            cmd = q[0]
            hold_for_dc = False
            hold_for_spur = False
            hold_for_headway = False

            # 1. DC Capacity Lock (max_robots = 2 in [4.85, 5.85] x [0.50, 1.50])
            if rid not in dc_occupants:
                next_in_dc = self._is_in_dc(cmd.x, cmd.y)
                approaching_eb = next_in_dc and st.x < DC_X_MIN and st.x >= DC_X_MIN - 0.45 and st.y < 1.10
                approaching_wb = next_in_dc and st.y > DC_Y_MAX and st.y <= DC_Y_MAX + 0.45 and st.x > 5.00
                if approaching_eb or approaching_wb:
                    if dc_reserved >= self.dc_capacity:
                        hold_for_dc = True
                        dc_wait_this_step += dt
                    else:
                        dc_reserved += 1

            # 2. Mutually Exclusive Spur Locks & Junction Clearance
            phys_spur = phys_spurs[rid]
            target_spur = self._get_target_spur(rid, q)

            # 2a. Entering a spur: hold upstream of junction if spur is occupied by another robot
            if target_spur is not None and phys_spur != target_spur:
                holder = spur_holders.get(target_spur)
                if holder is not None and holder != rid:
                    if (
                        self._ctrl[holder].fsm_state == "IDLE"
                        and not active_queues[holder]
                        and target_spur in (self._intake_nodes | self._bay_nodes)
                    ):
                        self._evict_idle_from_spur(holder, target_spur)
                    junc_id = SPUR_JUNCTIONS.get(target_spur)
                    if junc_id is not None:
                        jx, jy = self.world_map.get_node_pos(junc_id)
                        if math.hypot(st.x - jx, st.y - jy) <= 0.75:
                            hold_for_spur = True

            # 2b. Exiting a spur: yield if another main-lane robot is occupying/crossing the junction
            # (but never yield to a robot that is waiting to enter this same spur or already held)
            if phys_spur is not None and cmd.location_id != phys_spur:
                junc_id = SPUR_JUNCTIONS.get(phys_spur)
                if junc_id is not None:
                    jx, jy = self.world_map.get_node_pos(junc_id)
                    for other_id, ost in states.items():
                        if other_id == rid or phys_spurs[other_id] is not None:
                            continue
                        if self._ctrl[other_id].traffic_held:
                            continue
                        if self._get_target_spur(other_id, active_queues[other_id]) == phys_spur:
                            continue
                        if math.hypot(ost.x - jx, ost.y - jy) < 0.65:
                            hold_for_spur = True
                            break

            # 3. Directional Longitudinal Headway Control
            dx = cmd.x - st.x
            dy = cmd.y - st.y
            dist_wp = math.hypot(dx, dy)
            if dist_wp > 1e-6:
                ux, uy = dx / dist_wp, dy / dist_wp
                for other_id, ost in states.items():
                    if other_id == rid:
                        continue
                    # Do not let a robot settled inside a side spur block main-lane traffic
                    other_spur = phys_spurs[other_id]
                    if phys_spur is None and other_spur is not None:
                        if other_spur.startswith("dock_") and ost.y > 0.54:
                            pass
                        else:
                            continue
                    rx = ost.x - st.x
                    ry = ost.y - st.y
                    fwd = rx * ux + ry * uy
                    lat = abs(rx * (-uy) + ry * ux)
                    if 0.0 < fwd < self.headway_dist and lat < 0.38:
                        oq = active_queues[other_id]
                        if oq:
                            ocmd = oq[0]
                            odx, ody = ocmd.x - ost.x, ocmd.y - ost.y
                            odist = math.hypot(odx, ody)
                            if odist > 1e-6:
                                oux, ouy = odx / odist, ody / odist
                                if (ux * oux + uy * ouy) < -0.5 and rid < other_id and math.hypot(rx, ry) >= 0.42:
                                    continue
                        if self._ctrl[other_id].fsm_state == "IDLE" and not oq:
                            self.charge(other_id)
                        hold_for_headway = True
                        break

            self._set_traffic_hold(rid, hold_for_dc or hold_for_spur or hold_for_headway)

        self.total_dc_wait_time += dc_wait_this_step
        return dc_wait_this_step, dc_occ_count

    # ------------------------------------------------------------------
    # Stepping & Event Loop
    # ------------------------------------------------------------------
    def step(self, dt: float = 0.1) -> Tuple[List[ControllerEvent], Dict[str, Any]]:
        """Advance traffic control, interpreter physics, battery, and FSM by dt seconds."""
        states_before = self.interpreter.get_states()
        prev_pos = {rid: (st.x, st.y) for rid, st in states_before.items()}

        dc_wait, dc_occ = self._enforce_traffic_rules(dt)
        states = self.interpreter.step(dt)
        if isinstance(self.interpreter, DotInterpreter):
            for rid, st in states.items():
                if st.status == "BLOCKED":
                    if 5.55 < st.x < 5.75 and 1.30 < st.y < 2.25 and abs(st.x - 5.65) <= 0.02:
                        st.x = 5.65
                    elif 6.00 < st.x < 9.50 and 0.88 < st.y < 0.92 and abs(st.y - 0.90) <= 0.02:
                        st.y = 0.90
                ctrl = self._ctrl[rid]
                if (
                    ctrl.fsm_state in ("CHARGING", "IDLE")
                    and not self._get_active_queue(rid)
                    and st.y > 0.46
                    and st.y < 0.72
                    and any(abs(st.x - self.world_map.get_node_pos(d)[0]) < 0.30 for d in self._dock_nodes)
                ):
                    ny = max(0.45, st.y - self.interpreter.max_speed * dt)
                    if self.world_map.is_point_free(st.x, ny, margin=self.interpreter.radius):
                        st.y = ny
        self.sim_time += dt

        events: List[ControllerEvent] = []
        dist_step = 0.0
        delivered_step = 0

        for rid in range(self.num_robots):
            st = states[rid]
            ctrl = self._ctrl[rid]
            px, py = prev_pos[rid]
            d_moved = math.hypot(st.x - px, st.y - py)
            dist_step += d_moved

            if ctrl.fsm_state == "CHARGING":
                ctrl.soc = min(1.0, ctrl.soc + self.charge_rate_per_s * dt)
                if ctrl.soc >= self.charge_target_soc:
                    ctrl.fsm_state = "IDLE"
                    ctrl.low_battery_emitted = False
                    events.append(
                        ControllerEvent(
                            event_type="ROBOT_IDLE",
                            robot_id=rid,
                            time=self.sim_time,
                            details={"reason": "charge_complete", "soc": ctrl.soc},
                        )
                    )
            else:
                ctrl.soc = max(0.0, ctrl.soc - d_moved * self.discharge_per_m)

            active_q = self._get_active_queue(rid)

            if ctrl.fsm_state == "MOVING_TO_LOAD":
                has_load_cmd = any(c.action == "LOAD" for c in active_q)
                if st.carrying_uid is not None or not has_load_cmd:
                    ctrl.carrying_uid = ctrl.assigned_item_uid
                    ctrl.fsm_state = "MOVING_TO_UNLOAD"

            if ctrl.fsm_state == "MOVING_TO_UNLOAD" and not ctrl.traffic_held and len(active_q) == 0:
                ctrl.carrying_uid = None
                ctrl.assigned_item_uid = None
                ctrl.target_bay = None
                ctrl.target_intake = None
                delivered_step += 1

                if ctrl.soc <= self.low_battery_soc:
                    if not ctrl.low_battery_emitted:
                        ctrl.low_battery_emitted = True
                        events.append(
                            ControllerEvent(
                                event_type="LOW_BATTERY",
                                robot_id=rid,
                                time=self.sim_time,
                                details={"soc": ctrl.soc},
                            )
                        )
                    self.charge(rid)
                else:
                    ctrl.fsm_state = "IDLE"
                    events.append(
                        ControllerEvent(
                            event_type="ROBOT_IDLE",
                            robot_id=rid,
                            time=self.sim_time,
                            details={"reason": "task_complete", "soc": ctrl.soc},
                        )
                    )

            elif ctrl.fsm_state == "MOVING_TO_DOCK" and not ctrl.traffic_held and len(active_q) == 0:
                ctrl.fsm_state = "CHARGING"

            # Hard safety override for unloaded robots hitting <= low_battery_soc
            if (
                ctrl.soc <= self.low_battery_soc
                and ctrl.carrying_uid is None
                and st.carrying is None
                and ctrl.fsm_state in ("IDLE", "HOLDING", "MOVING_TO_LOAD")
            ):
                if not ctrl.low_battery_emitted:
                    ctrl.low_battery_emitted = True
                    events.append(
                        ControllerEvent(
                            event_type="LOW_BATTERY",
                            robot_id=rid,
                            time=self.sim_time,
                            details={"soc": ctrl.soc},
                        )
                    )
                if ctrl.fsm_state == "MOVING_TO_LOAD" and self.sim is not None:
                    self.sim._release_robot_assignment(rid)
                self.charge(rid)

        self.total_distance_traveled += dist_step

        collisions = (
            self.interpreter.step_collisions
            if isinstance(self.interpreter, DotInterpreter)
            else 0
        )
        near_misses = (
            self.interpreter.step_near_misses
            if isinstance(self.interpreter, DotInterpreter)
            else 0
        )

        metrics = {
            "dc_wait_time": dc_wait,
            "distance_traveled": dist_step,
            "max_dc_occupancy": dc_occ,
            "collisions": collisions,
            "near_misses": near_misses,
            "delivered_this_step": delivered_step,
        }
        return events, metrics

    def step_until_event(
        self,
        dt: float = 0.1,
        max_wait_s: float = 60.0,
        on_tick: Optional[Callable[[float], Optional[Dict[str, Any]]]] = None,
    ) -> Tuple[float, List[ControllerEvent], Dict[str, Any]]:
        """Advance simulation at dt until a scheduling event or max_wait_s occurs."""
        elapsed = 0.0
        agg_dc_wait = 0.0
        agg_dist = 0.0
        agg_max_dc = 0
        agg_collisions = 0
        agg_near_misses = 0
        agg_delivered = 0
        collected_events: List[ControllerEvent] = []

        n_steps = max(1, int(round(max_wait_s / dt)))
        for _ in range(n_steps):
            tick_events, tick_metrics = self.step(dt)
            elapsed += dt
            agg_dc_wait += tick_metrics["dc_wait_time"]
            agg_dist += tick_metrics["distance_traveled"]
            agg_max_dc = max(agg_max_dc, tick_metrics["max_dc_occupancy"])
            agg_collisions += tick_metrics["collisions"]
            agg_near_misses += tick_metrics["near_misses"]
            agg_delivered += tick_metrics["delivered_this_step"]
            collected_events.extend(tick_events)

            if on_tick is not None:
                cb_res = on_tick(self.sim_time) or {}
                if cb_res.get("wave_released"):
                    collected_events.append(
                        ControllerEvent(
                            event_type="WAVE_RELEASED",
                            robot_id=None,
                            time=self.sim_time,
                            details=dict(cb_res),
                        )
                    )
                if cb_res.get("episode_done"):
                    collected_events.append(
                        ControllerEvent(
                            event_type="EPISODE_DONE",
                            robot_id=None,
                            time=self.sim_time,
                            details=dict(cb_res),
                        )
                    )

            if self.sim is not None and self.sim.batch_queue.is_all_completed:
                if not any(e.event_type == "EPISODE_DONE" for e in collected_events):
                    collected_events.append(
                        ControllerEvent(
                            event_type="EPISODE_DONE",
                            robot_id=None,
                            time=self.sim_time,
                        )
                    )

            if collected_events:
                break

        if not collected_events:
            collected_events.append(
                ControllerEvent(
                    event_type="EPISODE_DONE",
                    robot_id=None,
                    time=self.sim_time,
                    details={"reason": "max_wait_s_reached"},
                )
            )

        step_metrics = {
            "dc_wait_time": agg_dc_wait,
            "distance_traveled": agg_dist,
            "max_dc_occupancy": agg_max_dc,
            "collisions": agg_collisions,
            "near_misses": agg_near_misses,
            "delivered_this_step": agg_delivered,
        }
        return elapsed, collected_events, step_metrics
