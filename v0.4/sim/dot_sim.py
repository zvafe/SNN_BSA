"""2D Holonomic Dot Warehouse Simulator for v0.4 SGNN Orchestration.

Reuses WorldMap, BatchQueue, and StorageInventory while delegating low-level
steering and collision handling to a modular CommandInterpreter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .batch_queue import BatchItem, BatchQueue, generate_random_batches
from .command_interpreter import (
    CommandInterpreter,
    DotInterpreter,
    RobotState,
    WaypointCommand,
    resample_waypoints,
)
from .inventory import StorageInventory
from .world_map import WorldMap


@dataclass
class SimMetrics:
    """Episode-level metrics for evaluating orchestrators."""

    delivered: int = 0
    total_items: int = 0
    collisions: int = 0
    near_misses: int = 0
    sim_time: float = 0.0
    makespan: Optional[float] = None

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
    """2D dot-physics warehouse simulation driven by a CommandInterpreter."""

    DELIVERY_STATIONS: Tuple[str, ...] = ("primary_line_1", "primary_line_2")

    def __init__(
        self,
        world_map: Optional[WorldMap] = None,
        num_robots: int = 4,
        max_time: float = 180.0,
        robot_radius: float = 0.20,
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

        if interpreter is not None:
            self.interpreter: CommandInterpreter = interpreter
        else:
            spawn_pts = self._default_spawn_positions(num_robots)
            self.interpreter = DotInterpreter(
                world_map=self.world_map,
                robot_positions=spawn_pts,
                radius=robot_radius,
                max_speed=max_speed,
                on_load=self._handle_load,
                on_unload=self._handle_unload,
            )

    def _default_spawn_positions(self, num_robots: int) -> List[Tuple[float, float]]:
        positions: List[Tuple[float, float]] = []
        for idx in range(num_robots):
            dock_id = f"dock_{idx}"
            if dock_id in self.world_map.nodes:
                positions.append(self.world_map.get_node_pos(dock_id))
            else:
                positions.append(
                    self.world_map.sample_free_position(
                        margin=self.robot_radius + 0.05,
                        avoid=positions,
                        min_other_dist=2.5 * self.robot_radius,
                    )
                )
        return positions

    def reset(
        self,
        seed: Optional[int] = None,
        num_robots: Optional[int] = None,
        num_batches: int = 3,
        min_items_per_batch: int = 2,
        max_items_per_batch: int = 4,
        custom_batches: Optional[List[List[Tuple[str, str]]]] = None,
    ) -> Dict[int, RobotState]:
        if num_robots is not None:
            self.num_robots = num_robots

        rng = np.random.default_rng(seed)
        self.inventory = StorageInventory()
        self.sim_time = 0.0
        self.delivered_count = 0
        self._delivered_this_step = 0

        if custom_batches is not None:
            self.batch_queue = BatchQueue(
                valid_items=self.inventory.valid_items,
                valid_locations=self.DELIVERY_STATIONS,
            )
            for idx, spec in enumerate(custom_batches, start=1):
                self.batch_queue.add_batch(batch_id=100 + idx, items_spec=spec, queue_order=idx)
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

    def assign_task_and_waypoints(
        self,
        robot_id: int,
        item_uid: str,
        source_bay: str,
        commands: Sequence[WaypointCommand],
        coarseness: Optional[float] = None,
    ) -> bool:
        """Assign (or preemptively reassign) a task and stream its waypoints.

        Loaded robots cannot be preempted until they UNLOAD their current item.
        """
        st = self.interpreter.get_states()[robot_id]
        if st.carrying is not None:
            return False

        item = self.items_by_uid.get(item_uid)
        if item is None or item.status == "COMPLETED":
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
        self.robot_assigned_uid[robot_id] = None
        self.delivered_count += 1
        self._delivered_this_step += 1
        return True

    def step(self, dt: float = 0.1) -> StepInfo:
        self._delivered_this_step = 0
        states = self.interpreter.step(dt)
        self.sim_time += dt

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

        done = self.batch_queue.is_all_completed or (self.sim_time >= self.max_time)
        return StepInfo(
            sim_time=self.sim_time,
            delivered_this_step=self._delivered_this_step,
            collisions_this_step=collisions,
            near_misses_this_step=near_misses,
            done=done,
            robot_states=states,
            pending_items=self.batch_queue.get_pending_items(),
        )

    def get_metrics(self) -> SimMetrics:
        collisions = (
            self.interpreter.total_collisions
            if isinstance(self.interpreter, DotInterpreter)
            else 0
        )
        near_misses = (
            self.interpreter.total_near_misses
            if isinstance(self.interpreter, DotInterpreter)
            else 0
        )
        makespan = self.sim_time if self.batch_queue.is_all_completed else None
        return SimMetrics(
            delivered=self.delivered_count,
            total_items=self.total_items,
            collisions=collisions,
            near_misses=near_misses,
            sim_time=self.sim_time,
            makespan=makespan,
        )
