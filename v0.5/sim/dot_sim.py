"""2D Holonomic Dot Warehouse Simulator for v0.5 JTI Pipera 2-Wave Scheduling.

Reuses WorldMap, BatchQueue, StorageInventory, and delegates low-level
traffic control, battery FSM, and event-driven stepping to RobotController.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .batch_queue import (
    BatchItem,
    BatchQueue,
    generate_jti_shift_batches,
    generate_random_batches,
)
from .command_interpreter import (
    CommandInterpreter,
    DotInterpreter,
    RobotState,
    WaypointCommand,
    resample_waypoints,
)
from .inventory import StorageInventory
from .robot_controller import ControllerEvent, RobotController
from .world_map import WorldMap


@dataclass
class SimMetrics:
    """Episode-level metrics for evaluating orchestrators."""

    delivered: int = 0
    total_items: int = 0
    collisions: int = 0
    contact_events: int = 0
    near_misses: int = 0
    wall_blocked_steps: int = 0
    sim_time: float = 0.0
    makespan: Optional[float] = None
    cp1_starvation_s: float = 0.0
    cp2_starvation_s: float = 0.0
    avg_batch_makespan: Optional[float] = None
    dc_wait_time: float = 0.0
    total_fleet_distance: float = 0.0
    deadhead_distance: float = 0.0
    max_dc_occupancy: int = 0
    mid_corridor_traversals: int = 0
    charge_trips: int = 0
    total_charge_time: float = 0.0
    min_soc: float = 1.0

    @property
    def delivery_rate(self) -> float:
        return self.delivered / max(1, self.total_items)


@dataclass
class StepInfo:
    """Per-step outcome returned by DotWarehouseSim.step()."""

    sim_time: float
    delivered_this_step: int
    collisions_this_step: int
    near_misses_this_step: int
    done: bool
    robot_states: Dict[int, RobotState]
    pending_items: List[BatchItem] = field(default_factory=list)


class DotWarehouseSim:
    """2D dot-physics warehouse simulation driven by RobotController."""

    DELIVERY_STATIONS: Tuple[str, ...] = ("cp1_start", "cp2_in")

    def __init__(
        self,
        world_map: Optional[WorldMap] = None,
        num_robots: int = 6,
        max_time: float = 300.0,
        robot_radius: float = 0.16,
        max_speed: float = 0.55,
        coarseness: float = 0.0,
        interpreter: Optional[CommandInterpreter] = None,
    ):
        self.world_map = world_map or WorldMap()
        self.num_robots = num_robots
        self.max_time = max_time
        self.robot_radius = robot_radius
        self.max_speed = max_speed
        self.coarseness = coarseness

        self.inventory = StorageInventory()
        self.batch_queue = BatchQueue()
        self.items_by_uid: Dict[str, BatchItem] = {}
        self.robot_assigned_uid: Dict[int, Optional[str]] = {}
        self.sim_time: float = 0.0
        self.delivered_count: int = 0
        self.total_items: int = 0
        self._delivered_this_step: int = 0
        self.cp1_starvation_s: float = 0.0
        self.cp2_starvation_s: float = 0.0
        self._prev_completed_batches: int = 0

        if interpreter is not None:
            self.interpreter: CommandInterpreter = interpreter
        else:
            spawn_pts = self._default_spawn_positions(num_robots)
            self.interpreter = DotInterpreter(
                world_map=self.world_map,
                robot_positions=spawn_pts,
                radius=robot_radius,
                max_speed=max_speed,
                arrival_tol=0.14,
                on_load=self._handle_load,
                on_unload=self._handle_unload,
            )

        self.controller = RobotController(
            world_map=self.world_map,
            interpreter=self.interpreter,
            sim=self,
        )

    def _default_spawn_positions(self, num_robots: int) -> List[Tuple[float, float]]:
        positions: List[Tuple[float, float]] = []
        rng = np.random.default_rng(0)
        for idx in range(num_robots):
            dock_id = f"dock_{idx}"
            if dock_id in self.world_map.nodes:
                positions.append(self.world_map.get_node_pos(dock_id))
            else:
                positions.append(
                    self.world_map.sample_free_position(
                        rng=rng,
                        margin=self.robot_radius + 0.05,
                        avoid_positions=positions,
                        min_other_dist=2.5 * self.robot_radius,
                    )
                )
        return positions

    def reset(
        self,
        seed: Optional[int] = None,
        num_robots: Optional[int] = None,
        num_batches: int = 5,
        min_items_per_batch: int = 2,
        max_items_per_batch: int = 4,
        custom_batches: Optional[List[List[Tuple[str, str]]]] = None,
        jti_shift: bool = False,
        base_pipe_delay: float = 10.0,
        base_wave2_window: float = 22.0,
    ) -> Dict[int, RobotState]:
        if num_robots is not None:
            self.num_robots = num_robots

        rng = np.random.default_rng(seed)
        self.inventory = StorageInventory()
        self.sim_time = 0.0
        self.delivered_count = 0
        self._delivered_this_step = 0
        self.cp1_starvation_s = 0.0
        self.cp2_starvation_s = 0.0
        self._prev_completed_batches = 0

        if custom_batches is not None:
            self.batch_queue = BatchQueue(
                valid_items=self.inventory.valid_items,
                valid_locations=self.DELIVERY_STATIONS,
            )
            for idx, spec in enumerate(custom_batches, start=1):
                self.batch_queue.add_batch(batch_id=100 + idx, items_spec=spec, queue_order=idx)
        elif jti_shift:
            self.batch_queue = generate_jti_shift_batches(
                num_batches=num_batches,
                rng=rng,
                base_pipe_delay=base_pipe_delay,
                base_wave2_window=base_wave2_window,
            )
        else:
            self.batch_queue = generate_random_batches(
                valid_items=self.inventory.valid_items,
                valid_delivery_points=self.DELIVERY_STATIONS,
                num_batches=num_batches,
                min_items_per_batch=min_items_per_batch,
                max_items_per_batch=max_items_per_batch,
                rng=rng,
            )

        self.items_by_uid = {
            item.item_uid: item
            for batch in self.batch_queue.batches
            for item in batch.items
        }
        self.total_items = len(self.items_by_uid)
        self.robot_assigned_uid = {rid: None for rid in range(self.num_robots)}

        spawn_pts = self._default_spawn_positions(self.num_robots)
        if isinstance(self.interpreter, DotInterpreter):
            self.interpreter.reset(spawn_pts)
        else:
            for rid in range(self.num_robots):
                self.interpreter.clear(rid)

        self.controller.reset()
        return self.interpreter.get_states()

    def _release_robot_assignment(self, robot_id: int) -> None:
        """Roll back an unloaded robot's previous reservation on preemption."""
        old_uid = self.robot_assigned_uid.get(robot_id)
        if old_uid is None:
            return
        old_item = self.items_by_uid.get(old_uid)
        if old_item is not None and old_item.status == "ASSIGNED":
            self.inventory.rollback(f"res_{old_uid}")
            old_item.status = "PENDING"
            old_item.assigned_robot = None
            old_item.source_bay = None
        self.robot_assigned_uid[robot_id] = None

    def assign_task(
        self,
        robot_id: int,
        item_uid: str,
        bay_id: str,
        intake_id: str,
    ) -> bool:
        """Assign a task via RobotController (routes along JTI lanes with locks)."""
        return self.controller.assign_task(robot_id, item_uid, bay_id, intake_id)

    def charge_robot(self, robot_id: int, dock_id: Optional[str] = None) -> bool:
        """Route an unloaded robot to a charging dock via RobotController."""
        return self.controller.charge(robot_id, dock_id)

    def assign_task_and_waypoints(
        self,
        robot_id: int,
        item_uid: str,
        source_bay: str,
        commands: Sequence[WaypointCommand],
        coarseness: Optional[float] = None,
    ) -> bool:
        """Reserve inventory item and push WaypointCommands to interpreter."""
        st = self.interpreter.get_states()[robot_id]
        if st.carrying is not None:
            return False

        item = self.items_by_uid.get(item_uid)
        if item is None or item.status == "COMPLETED" or not item.released:
            return False

        current_uid = self.robot_assigned_uid.get(robot_id)
        if current_uid != item_uid:
            if item.status != "PENDING":
                return False
            self._release_robot_assignment(robot_id)
            if not self.inventory.reserve(f"res_{item_uid}", source_bay, qty=1):
                return False
            item.status = "ASSIGNED"
            item.assigned_robot = f"robot_{robot_id}"
            item.source_bay = source_bay
            self.robot_assigned_uid[robot_id] = item_uid

        eff_coarseness = self.coarseness if coarseness is None else coarseness
        filtered = resample_waypoints(commands, coarseness=eff_coarseness)
        self.interpreter.push_commands(robot_id, filtered, replace=True)
        return True

    def push_idle_waypoints(
        self,
        robot_id: int,
        commands: Sequence[WaypointCommand],
        coarseness: Optional[float] = None,
    ) -> None:
        """Stream repositioning/yield MOVE waypoints for an unassigned robot."""
        eff_coarseness = self.coarseness if coarseness is None else coarseness
        filtered = resample_waypoints(commands, coarseness=eff_coarseness)
        self.interpreter.push_commands(robot_id, filtered, replace=True)

    def _handle_load(
        self, robot_id: int, cmd: WaypointCommand
    ) -> Optional[Tuple[str, str]]:
        uid = cmd.item_uid or self.robot_assigned_uid.get(robot_id)
        if uid is None:
            return None
        committed = self.inventory.commit_pickup(f"res_{uid}")
        if committed is None:
            return None
        _, item_name, _ = committed
        return (item_name, uid)

    def _handle_unload(
        self,
        robot_id: int,
        cmd: WaypointCommand,
        carrying: Optional[str],
        carrying_uid: Optional[str],
    ) -> bool:
        uid = carrying_uid or cmd.item_uid or self.robot_assigned_uid.get(robot_id)
        if uid is None or carrying is None:
            return False
        item = self.items_by_uid.get(uid)
        if item is None:
            return False
        if cmd.location_id is not None and cmd.location_id != item.at_location:
            return False

        item.status = "COMPLETED"
        item.completed_time = self.sim_time
        self.robot_assigned_uid[robot_id] = None
        self.delivered_count += 1
        self._delivered_this_step += 1
        return True

    def _update_waves_and_starvation(self, dt: float) -> Dict[str, Any]:
        """Update coupled Wave 2 releases and accumulate Primary starvation times."""
        newly_released = self.batch_queue.update_waves(self.sim_time)
        cp1_starv_dt = 0.0
        cp2_starv_dt = 0.0

        for batch in self.batch_queue.batches:
            if (
                not batch.wave1_completed
                and batch.wave1_deadline is not None
                and self.sim_time > batch.wave1_deadline
            ):
                cp1_starv_dt += dt

            if (
                batch.wave2_released
                and any(it.status != "COMPLETED" for it in batch.wave2_items)
                and batch.wave2_deadline is not None
                and self.sim_time > batch.wave2_deadline
            ):
                cp2_starv_dt += dt

        self.cp1_starvation_s += cp1_starv_dt
        self.cp2_starvation_s += cp2_starv_dt
        done = self.batch_queue.is_all_completed or (self.sim_time >= self.max_time)
        return {
            "wave_released": len(newly_released) > 0,
            "newly_released_batches": newly_released,
            "cp1_starv_dt": cp1_starv_dt,
            "cp2_starv_dt": cp2_starv_dt,
            "episode_done": done,
        }

    def step(self, dt: float = 0.1) -> StepInfo:
        self._delivered_this_step = 0
        _, metrics = self.controller.step(dt)
        self.sim_time = self.controller.sim_time
        wave_info = self._update_waves_and_starvation(dt)

        return StepInfo(
            sim_time=self.sim_time,
            delivered_this_step=self._delivered_this_step,
            collisions_this_step=int(metrics["collisions"]),
            near_misses_this_step=int(metrics["near_misses"]),
            done=bool(wave_info["episode_done"]),
            robot_states=self.interpreter.get_states(),
            pending_items=self.batch_queue.get_pending_items(),
        )

    def step_until_event(
        self,
        dt: float = 0.1,
        max_wait_s: float = 60.0,
    ) -> Tuple[float, List[ControllerEvent], Dict[str, Any]]:
        """Advance simulation until a scheduling event or episode completion."""
        self._delivered_this_step = 0
        cp1_acc = 0.0
        cp2_acc = 0.0
        delivered_before = self.delivered_count
        batches_before = sum(1 for b in self.batch_queue.batches if b.is_completed)

        def _on_tick(cur_t: float) -> Dict[str, Any]:
            nonlocal cp1_acc, cp2_acc
            self.sim_time = cur_t
            res = self._update_waves_and_starvation(dt)
            cp1_acc += res["cp1_starv_dt"]
            cp2_acc += res["cp2_starv_dt"]
            return res

        eff_max_wait = min(max_wait_s, max(dt, self.max_time - self.sim_time))
        elapsed, events, step_metrics = self.controller.step_until_event(
            dt=dt,
            max_wait_s=eff_max_wait,
            on_tick=_on_tick,
        )
        self.sim_time = self.controller.sim_time

        batches_now = sum(1 for b in self.batch_queue.batches if b.is_completed)
        deadhead_m = float(step_metrics.get("deadhead_distance", 0.0))

        step_metrics["cp1_starv_dt"] = cp1_acc
        step_metrics["cp2_starv_dt"] = cp2_acc
        step_metrics["boxes_delivered"] = self.delivered_count - delivered_before
        step_metrics["batches_done"] = batches_now - batches_before
        step_metrics["deadhead_m"] = deadhead_m
        step_metrics["dc_waits"] = float(step_metrics["dc_wait_time"])
        step_metrics["done"] = self.batch_queue.is_all_completed or (self.sim_time >= self.max_time)
        return elapsed, events, step_metrics

    def get_metrics(self) -> SimMetrics:
        is_dot = isinstance(self.interpreter, DotInterpreter)
        collisions = self.interpreter.total_collisions if is_dot else 0
        contact_events = self.interpreter.total_contact_events if is_dot else 0
        near_misses = self.interpreter.total_near_misses if is_dot else 0
        wall_blocked_steps = self.interpreter.total_blocked_steps if is_dot else 0
        makespan = self.sim_time if self.batch_queue.is_all_completed else None
        completed_times = [
            b.completed_time for b in self.batch_queue.batches if b.completed_time is not None
        ]
        avg_batch_ms = (
            float(sum(completed_times) / len(completed_times))
            if completed_times
            else None
        )
        return SimMetrics(
            delivered=self.delivered_count,
            total_items=self.total_items,
            collisions=collisions,
            contact_events=contact_events,
            near_misses=near_misses,
            wall_blocked_steps=wall_blocked_steps,
            sim_time=self.sim_time,
            makespan=makespan,
            cp1_starvation_s=self.cp1_starvation_s,
            cp2_starvation_s=self.cp2_starvation_s,
            avg_batch_makespan=avg_batch_ms,
            dc_wait_time=self.controller.total_dc_wait_time,
            total_fleet_distance=self.controller.total_distance_traveled,
            deadhead_distance=self.controller.total_deadhead_distance,
            max_dc_occupancy=self.controller.max_dc_occupancy,
            mid_corridor_traversals=self.controller.mid_corridor_traversals,
            charge_trips=self.controller.total_charge_trips,
            total_charge_time=self.controller.total_charge_time,
            min_soc=self.controller.min_soc_seen,
        )
