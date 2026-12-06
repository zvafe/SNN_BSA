"""Main 2D Warehouse Simulation Environment for SNN Training."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .batch_queue import BatchQueue, generate_random_batches
from .inventory import StorageInventory
from .khepera4 import Khepera4Robot
from .orchestrator import GreedyOrchestrator, RobotTaskState
from .world_map import WorldMap


class WarehouseSimulation:
    """2D Khepera 4 swarm simulation with greedy orchestration."""

    def __init__(
        self,
        world_map: Optional[WorldMap] = None,
        inventory: Optional[StorageInventory] = None,
        batch_queue: Optional[BatchQueue] = None,
        num_docked_robots: int = 4,
        num_random_robots: int = 2,
        queue_spacing: float = 0.24,
        seed: Optional[int] = 42,
    ):
        self.rng = np.random.default_rng(seed)
        self.world_map = world_map or WorldMap()
        self.inventory = inventory or StorageInventory()

        delivery_stations = sorted(self.world_map.get_delivery_stations().keys())
        self.batch_queue = batch_queue or generate_random_batches(
            valid_items=self.inventory.valid_items,
            valid_delivery_points=delivery_stations,
            num_batches=3,
            min_items_per_batch=2,
            max_items_per_batch=4,
            rng=self.rng,
        )

        self.orchestrator = GreedyOrchestrator(
            world_map=self.world_map,
            inventory=self.inventory,
            batch_queue=self.batch_queue,
            queue_spacing=queue_spacing,
        )

        self.robots: Dict[str, Khepera4Robot] = {}
        self.sim_time: float = 0.0
        self.step_count: int = 0
        self.min_inter_robot_dist_observed: float = float("inf")

        self._spawn_robots(num_docked_robots, num_random_robots)

    def _spawn_robots(self, num_docked: int, num_random: int) -> None:
        dock_ids = sorted(self.world_map.get_charging_docks().keys())
        if num_docked + num_random > len(dock_ids):
            raise ValueError(
                f"Total robots ({num_docked + num_random}) exceeds charging docks ({len(dock_ids)})."
            )

        robot_idx = 0
        occupied_positions: List[Tuple[float, float]] = []

        # Spawn most robots on charging docks (facing West out of the dock)
        for dock_id in dock_ids[:num_docked]:
            dx, dy = self.world_map.get_node_pos(dock_id)
            rid = f"khepera_{robot_idx}"
            robot_idx += 1
            robot = Khepera4Robot(robot_id=rid, x=dx, y=dy, theta=math.pi)
            self.robots[rid] = robot
            self.orchestrator.register_robot_on_dock(rid, dock_id)
            occupied_positions.append((dx, dy))

        # Spawn a couple of robots randomly on the map with task: return to an empty charging dock
        for _ in range(num_random):
            rx, ry = self.world_map.sample_free_position(
                self.rng,
                margin=0.22,
                avoid_positions=occupied_positions,
                min_other_dist=0.40,
            )
            rtheta = float(self.rng.uniform(-math.pi, math.pi))
            rid = f"khepera_{robot_idx}"
            robot_idx += 1
            robot = Khepera4Robot(robot_id=rid, x=rx, y=ry, theta=rtheta)
            self.robots[rid] = robot
            self.orchestrator.register_robot_return_to_dock(robot)
            occupied_positions.append((rx, ry))

    def step(self, dt: float = 0.05) -> Dict[str, dict]:
        """Advance simulation by dt seconds and return per-robot SNN observations."""
        self.orchestrator.update(self.robots, dt=dt, sim_time=self.sim_time)
        self.sim_time += dt
        self.step_count += 1

        # Track minimum inter-robot distance
        robot_list = list(self.robots.values())
        for i in range(len(robot_list)):
            for j in range(i + 1, len(robot_list)):
                d = math.hypot(
                    robot_list[i].x - robot_list[j].x,
                    robot_list[i].y - robot_list[j].y,
                )
                if d < self.min_inter_robot_dist_observed:
                    self.min_inter_robot_dist_observed = d

        return self.get_observations()

    def get_observations(self) -> Dict[str, dict]:
        """Return structured state & front-ultrasonic observations for SNN training."""
        obs: Dict[str, dict] = {}
        for rid, robot in self.robots.items():
            a = self.orchestrator.assignments[rid]
            us = robot.last_ultrasonic
            obs[rid] = {
                "x": robot.x,
                "y": robot.y,
                "theta": robot.theta,
                "v": robot.v,
                "w": robot.w,
                "wheel_velocities": robot.wheel_velocities,
                "ultrasonic_rays": list(us.rays) if us else [robot.us_max_range] * robot.us_samples,
                "ultrasonic_min": us.min_distance if us else robot.us_max_range,
                "state": a.state.value,
                "target": a.waypoints[0] if a.waypoints else None,
            }
        return obs

    def is_done(self) -> bool:
        """True when all batches are completed and all robots have returned to docks."""
        if not self.batch_queue.is_all_completed:
            return False
        return all(
            a.state in (RobotTaskState.DOCKED, RobotTaskState.IDLE)
            for a in self.orchestrator.assignments.values()
        )

    def run(self, max_time: float = 180.0, dt: float = 0.05) -> dict:
        """Run simulation until completion or max_time."""
        while self.sim_time < max_time and not self.is_done():
            self.step(dt=dt)
        return self.get_metrics()

    def get_metrics(self) -> dict:
        total_collisions = sum(r.collision_count for r in self.robots.values())
        total_distance = sum(r.total_distance for r in self.robots.values())
        return {
            "sim_time_s": round(self.sim_time, 2),
            "steps": self.step_count,
            "all_batches_completed": self.batch_queue.is_all_completed,
            "completed_deliveries": self.orchestrator.completed_deliveries,
            "total_collisions": total_collisions,
            "min_inter_robot_dist_m": round(self.min_inter_robot_dist_observed, 4),
            "total_distance_m": round(total_distance, 2),
        }
