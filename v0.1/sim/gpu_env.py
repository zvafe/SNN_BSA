"""GPU-vectorized 2D Warehouse Simulation for Option A SNN + EONS training.

Follows RULES.md:
- Persistent static GPU buffers updated in-place (no per-step allocations)
- Zero GPU-to-CPU syncs inside hot step loops
- Squared Euclidean distances for constant-threshold checks
- Tensor Core aligned observation dimension (16)
- 45 cm (0.45 m) front-facing ultrasonic sensor
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .batch_queue import BatchQueue, generate_random_batches
from .inventory import StorageInventory
from .world_map import WorldMap


# Robot task states (mirrors orchestrator.py)
STATE_IDLE = 0
STATE_MOVING_TO_BAY = 1
STATE_LOADING = 2
STATE_MOVING_TO_STATION = 3
STATE_UNLOADING = 4
STATE_RETURNING_TO_DOCK = 5

# Item statuses
ITEM_INACTIVE = 0
ITEM_PENDING = 1
ITEM_ASSIGNED = 2
ITEM_PICKED_UP = 3
ITEM_COMPLETED = 4


@dataclass
class ScenarioSpec:
    """Deterministic scenario definition for multi-scenario EONS evaluation."""

    name: str
    seed: int
    num_batches: int = 3
    min_items: int = 2
    max_items: int = 3
    inject_time: Optional[float] = None
    inject_items: Optional[List[Tuple[str, str]]] = None
    shuffle_time: Optional[float] = None


def build_default_scenarios() -> List[ScenarioSpec]:
    """4-scenario suite: standard, runtime order injection, runtime shuffle, bay contention."""
    return [
        ScenarioSpec(name="standard_queue", seed=42, num_batches=5, min_items=2, max_items=15),
        ScenarioSpec(
            name="runtime_injection",
            seed=101,
            num_batches=4,
            min_items=2,
            max_items=15,
            inject_time=18.0,
            inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")],
        ),
        ScenarioSpec(
            name="runtime_shuffle",
            seed=202,
            num_batches=5,
            min_items=2,
            max_items=15,
            shuffle_time=15.0,
        ),
        ScenarioSpec(name="bay_contention", seed=303, num_batches=5, min_items=2, max_items=15),
    ]


def compute_scaled_max_time(
    scenarios: List[ScenarioSpec],
    num_robots: int = 6,
    min_time: float = 120.0,
) -> float:
    """Scale episode horizon dynamically with max item count across scenarios."""
    max_items = 0
    for sc in scenarios:
        est = sc.num_batches * sc.max_items + (len(sc.inject_items) if sc.inject_items else 0)
        if est > max_items:
            max_items = est
    return max(min_time, 45.0 + max_items * (20.0 / max(1, num_robots)))


def build_curriculum_scenarios(stage: int) -> Tuple[List[ScenarioSpec], int, float]:
    """Return (scenarios, num_robots, safety_weight) for 3-stage curriculum.

    Stage 1 (Epochs 0-59):   2 robots, 1-2 small batches, heavy safety weight (0.38).
    Stage 2 (Epochs 60-149): 6 robots, 2-3 batches with injections/shuffles (0.28).
    Stage 3 (Epochs 150+):   6 robots, full 5-batch stress test (0.23).
    """
    if stage == 1:
        scenarios = [
            ScenarioSpec(name="s1_small_1", seed=42, num_batches=1, min_items=2, max_items=3),
            ScenarioSpec(name="s1_small_2", seed=101, num_batches=2, min_items=1, max_items=2),
            ScenarioSpec(name="s1_small_3", seed=202, num_batches=2, min_items=1, max_items=3),
            ScenarioSpec(name="s1_small_4", seed=303, num_batches=1, min_items=2, max_items=4),
        ]
        return scenarios, 2, 0.38
    if stage == 2:
        scenarios = [
            ScenarioSpec(name="s2_mid_std", seed=42, num_batches=3, min_items=2, max_items=6),
            ScenarioSpec(
                name="s2_mid_inject",
                seed=101,
                num_batches=2,
                min_items=2,
                max_items=6,
                inject_time=15.0,
                inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")],
            ),
            ScenarioSpec(
                name="s2_mid_shuffle",
                seed=202,
                num_batches=3,
                min_items=2,
                max_items=6,
                shuffle_time=12.0,
            ),
            ScenarioSpec(name="s2_mid_contend", seed=303, num_batches=3, min_items=2, max_items=7),
        ]
        return scenarios, 6, 0.28
    return build_default_scenarios(), 6, 0.23


class GPUWarehouseEnv:
    """Batched [B, R] warehouse environment running entirely on CUDA."""

    OBS_DIM = 16  # Aligned to 16 for Tensor Cores (RULES.md 4.1)

    def __init__(
        self,
        batch_size: int,
        scenarios: List[ScenarioSpec],
        world_map: Optional[WorldMap] = None,
        inventory: Optional[StorageInventory] = None,
        num_robots: int = 6,
        max_items: int = 80,
        dt: float = 0.05,
        max_time: float = 120.0,
        us_max_range: float = 0.45,
        use_los_waypoint: bool = True,
        device: str = "cuda",
    ):
        self.B = batch_size
        self.R = num_robots
        self.Q = max_items
        self.dt = dt
        self.max_time = max_time
        self.use_los_waypoint = use_los_waypoint
        self.device = torch.device(device)

        self.world_map = world_map or WorldMap()
        self.inventory = inventory or StorageInventory()
        self.scenarios = scenarios
        self.M = len(scenarios)
        if self.B % self.M != 0:
            raise ValueError(f"batch_size ({self.B}) must be divisible by num_scenarios ({self.M}).")
        self.P = self.B // self.M

        # Physical constants matching Khepera4Robot (with us_max_range = 0.45 m)
        self.radius = 0.070
        self.us_offset_x = 0.0636
        self.us_min_range = 0.02
        self.us_max_range = us_max_range
        self.us_samples = 5
        self.max_v = 0.55
        self.max_w = 2.80
        self.max_dv = 2.00 * dt
        self.max_dw = 4.00 * dt
        self.dwell_time = 0.40
        self.safe_clearance = 0.20
        self.goal_tol_sq = 0.14 * 0.14
        self.collision_dist_sq = (2.0 * self.radius) ** 2
        self.safe_dist_sq = self.safe_clearance ** 2

        # Static map geometry tensors
        obs_mins = [[o.min_x, o.min_y] for o in self.world_map.obstacles]
        obs_maxs = [[o.max_x, o.max_y] for o in self.world_map.obstacles]
        self.obs_min = torch.tensor(obs_mins, dtype=torch.float32, device=self.device)  # [O, 2]
        self.obs_max = torch.tensor(obs_maxs, dtype=torch.float32, device=self.device)  # [O, 2]
        self.O = self.obs_min.shape[0]
        if self.O > 0:
            wp_margin = self.radius + 0.14
            c00 = torch.stack([self.obs_min[:, 0] - wp_margin, self.obs_min[:, 1] - wp_margin], dim=-1)
            c10 = torch.stack([self.obs_max[:, 0] + wp_margin, self.obs_min[:, 1] - wp_margin], dim=-1)
            c11 = torch.stack([self.obs_max[:, 0] + wp_margin, self.obs_max[:, 1] + wp_margin], dim=-1)
            c01 = torch.stack([self.obs_min[:, 0] - wp_margin, self.obs_max[:, 1] + wp_margin], dim=-1)
            self.obs_corners = torch.stack([c00, c10, c11, c01], dim=1)  # [O, 4, 2]
            self.obs_inf_min = self.obs_min - self.radius
            self.obs_inf_max = self.obs_max + self.radius
        self.width_m = float(self.world_map.width_m)
        self.height_m = float(self.world_map.height_m)

        # Dock positions [D, 2]
        dock_ids = sorted(self.world_map.get_charging_docks().keys())
        self.dock_pos = torch.tensor(
            [self.world_map.get_node_pos(d) for d in dock_ids],
            dtype=torch.float32,
            device=self.device,
        )  # [D, 2]
        self.D = self.dock_pos.shape[0]

        # Ultrasonic relative angles [5]: -90, -45, 0, +45, +90 deg
        angles = np.linspace(-0.5 * math.pi, 0.5 * math.pi, self.us_samples, dtype=np.float32)
        self.us_angles_rel = torch.tensor(angles, dtype=torch.float32, device=self.device)

        # Eye mask for self-exclusion in [R, R]
        self.self_mask = torch.eye(self.R, dtype=torch.bool, device=self.device).unsqueeze(0)  # [1, R, R]

        # Pre-allocate persistent static state buffers (RULES.md 2.2)
        self.pos = torch.zeros((self.B, self.R, 2), dtype=torch.float32, device=self.device)
        self.theta = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.v = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.w = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_v = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_w = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)

        self.robot_state = torch.zeros((self.B, self.R), dtype=torch.int64, device=self.device)
        self.robot_item = torch.zeros((self.B, self.R), dtype=torch.int64, device=self.device)
        self.robot_dock = torch.zeros((self.B, self.R), dtype=torch.int64, device=self.device)
        self.robot_goal = torch.zeros((self.B, self.R, 2), dtype=torch.float32, device=self.device)
        self.robot_dwell = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_goal_dist = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)

        # Item queue buffers [B, Q]
        self.item_bay_pos = torch.zeros((self.B, self.Q, 2), dtype=torch.float32, device=self.device)
        self.item_st_pos = torch.zeros((self.B, self.Q, 2), dtype=torch.float32, device=self.device)
        self.item_status = torch.zeros((self.B, self.Q), dtype=torch.int64, device=self.device)
        self.item_priority = torch.zeros((self.B, self.Q), dtype=torch.float32, device=self.device)
        self.item_active_t = torch.zeros((self.B, self.Q), dtype=torch.float32, device=self.device)
        self.item_deliv_t = torch.zeros((self.B, self.Q), dtype=torch.float32, device=self.device)
        self.item_valid = torch.zeros((self.B, self.Q), dtype=torch.bool, device=self.device)
        self.shuffle_time = torch.full((self.B,), 1e9, dtype=torch.float32, device=self.device)
        self.shuffled_done = torch.zeros((self.B,), dtype=torch.bool, device=self.device)

        # Episode metrics accumulators [B]
        self.sim_time = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.makespan = torch.full((self.B,), self.max_time, dtype=torch.float32, device=self.device)
        self.done_mask = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
        self.in_collision = torch.zeros((self.B, self.R), dtype=torch.bool, device=self.device)
        self.collisions = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.unsafe_steps = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.total_dist = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.total_jerk = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.total_spin = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.align_accum = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.progress_shaping = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.last_progress_time = torch.zeros((self.B,), dtype=torch.float32, device=self.device)
        self.last_progress_count = torch.zeros((self.B,), dtype=torch.int64, device=self.device)

        # Pre-allocated observation & scratch buffers
        self.obs_buf = torch.zeros((self.B, self.R, self.OBS_DIM), dtype=torch.float32, device=self.device)
        self.us_rays_buf = torch.zeros((self.B, self.R, self.us_samples), dtype=torch.float32, device=self.device)
        self.nearest_robot_d2 = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)

        # Pre-build scenario templates on CPU once, then broadcast to [P, M, ...] -> [B, ...]
        self._build_scenario_templates()
        try:
            self._compiled_step = torch.compile(self._step_impl, mode="default")
        except Exception:
            self._compiled_step = self._step_impl

    def _build_scenario_templates(self) -> None:
        """Build deterministic initial states & queues for the M scenarios."""
        delivery_stations = sorted(self.world_map.get_delivery_stations().keys())

        init_pos = np.zeros((self.M, self.R, 2), dtype=np.float32)
        init_theta = np.zeros((self.M, self.R), dtype=np.float32)
        init_bay = np.zeros((self.M, self.Q, 2), dtype=np.float32)
        init_st = np.zeros((self.M, self.Q, 2), dtype=np.float32)
        init_status = np.zeros((self.M, self.Q), dtype=np.int64)
        init_prio = np.zeros((self.M, self.Q), dtype=np.float32)
        init_act_t = np.zeros((self.M, self.Q), dtype=np.float32)
        init_valid = np.zeros((self.M, self.Q), dtype=bool)
        init_shuf_t = np.full((self.M,), 1e9, dtype=np.float32)

        dock_ids = sorted(self.world_map.get_charging_docks().keys())
        for m, sc in enumerate(self.scenarios):
            rng = np.random.default_rng(sc.seed)
            bq = generate_random_batches(
                valid_items=self.inventory.valid_items,
                valid_delivery_points=delivery_stations,
                num_batches=sc.num_batches,
                min_items_per_batch=sc.min_items,
                max_items_per_batch=sc.max_items,
                rng=rng,
            )
            # Spawn R robots on docks (facing West = pi)
            for r in range(self.R):
                dx, dy = self.world_map.get_node_pos(dock_ids[r])
                init_pos[m, r] = [dx, dy]
                init_theta[m, r] = math.pi

            # Populate items
            q_idx = 0
            for batch in bq.batches:
                for it in batch.items:
                    if q_idx >= self.Q:
                        break
                    bays = self.inventory.find_bays_for_item(it.item)
                    bay_pos = self.world_map.get_node_pos(bays[q_idx % len(bays)])
                    st_pos = self.world_map.get_node_pos(it.at_location)
                    init_bay[m, q_idx] = bay_pos
                    init_st[m, q_idx] = st_pos
                    init_status[m, q_idx] = ITEM_PENDING
                    init_prio[m, q_idx] = float(max(1, 10 - batch.queue_order))
                    init_act_t[m, q_idx] = 0.0
                    init_valid[m, q_idx] = True
                    q_idx += 1

            # Optional runtime-injected items
            if sc.inject_time is not None and sc.inject_items:
                for item_name, loc in sc.inject_items:
                    if q_idx >= self.Q:
                        break
                    bays = self.inventory.find_bays_for_item(item_name)
                    bay_pos = self.world_map.get_node_pos(bays[q_idx % len(bays)])
                    st_pos = self.world_map.get_node_pos(loc)
                    init_bay[m, q_idx] = bay_pos
                    init_st[m, q_idx] = st_pos
                    init_status[m, q_idx] = ITEM_INACTIVE
                    init_prio[m, q_idx] = 12.0  # High priority rush order
                    init_act_t[m, q_idx] = float(sc.inject_time)
                    init_valid[m, q_idx] = True
                    q_idx += 1

            if sc.shuffle_time is not None:
                init_shuf_t[m] = float(sc.shuffle_time)

        # Broadcast [M, ...] -> [P, M, ...] -> [B, ...]
        def _bcast(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            t = torch.tensor(arr, dtype=dtype, device=self.device).unsqueeze(0)
            return t.expand(self.P, *t.shape[1:]).reshape(self.B, *arr.shape[1:]).contiguous()

        self.tpl_pos = _bcast(init_pos, torch.float32)
        self.tpl_theta = _bcast(init_theta, torch.float32)
        self.tpl_bay = _bcast(init_bay, torch.float32)
        self.tpl_st = _bcast(init_st, torch.float32)
        self.tpl_status = _bcast(init_status, torch.int64)
        self.tpl_prio = _bcast(init_prio, torch.float32)
        self.tpl_act_t = _bcast(init_act_t, torch.float32)
        self.tpl_valid = _bcast(init_valid, torch.bool)
        self.tpl_shuf_t = _bcast(init_shuf_t, torch.float32)
        self.tpl_total_items = self.tpl_valid.sum(dim=1).to(torch.float32).clamp(min=1.0)  # [B]

    def reset(self) -> torch.Tensor:
        """Reset all B environments in-place and return initial observations [B, R, 16]."""
        self.pos.copy_(self.tpl_pos)
        self.theta.copy_(self.tpl_theta)
        self.v.zero_()
        self.w.zero_()
        self.prev_v.zero_()
        self.prev_w.zero_()

        self.robot_state.fill_(STATE_IDLE)
        self.robot_item.zero_()
        docks = torch.arange(self.R, dtype=torch.int64, device=self.device).unsqueeze(0).expand(self.B, self.R)
        self.robot_dock.copy_(docks)
        self.robot_goal.copy_(self.pos)
        self.robot_dwell.zero_()
        self.prev_goal_dist.zero_()

        self.item_bay_pos.copy_(self.tpl_bay)
        self.item_st_pos.copy_(self.tpl_st)
        self.item_status.copy_(self.tpl_status)
        self.item_priority.copy_(self.tpl_prio)
        self.item_active_t.copy_(self.tpl_act_t)
        self.item_deliv_t.fill_(self.max_time)
        self.item_valid.copy_(self.tpl_valid)
        self.shuffle_time.copy_(self.tpl_shuf_t)
        self.shuffled_done.zero_()

        self.sim_time.zero_()
        self.makespan.fill_(self.max_time)
        self.done_mask.zero_()
        self.in_collision.zero_()
        self.collisions.zero_()
        self.unsafe_steps.zero_()
        self.total_dist.zero_()
        self.total_jerk.zero_()
        self.total_spin.zero_()
        self.align_accum.zero_()
        self.progress_shaping.zero_()
        self.last_progress_time.zero_()
        self.last_progress_count.zero_()

        self._dispatch_tasks()
        self._sense_and_observe()
        return self.obs_buf

    def _dispatch_tasks(self) -> None:
        """Vectorized Option A dynamic task bidder across [B, R] without loops over B."""
        # 1. Activate newly arriving runtime orders
        activate = (self.item_status == ITEM_INACTIVE) & self.item_valid & (
            self.sim_time.unsqueeze(1) >= self.item_active_t
        )
        self.item_status = torch.where(activate, ITEM_PENDING, self.item_status)

        # 2. Runtime priority shuffle (reverses priorities of pending items once)
        do_shuf = (~self.shuffled_done) & (self.sim_time >= self.shuffle_time)
        if_shuf = do_shuf.unsqueeze(1) & (self.item_status == ITEM_PENDING)
        self.item_priority = torch.where(if_shuf, 15.0 - self.item_priority, self.item_priority)
        self.shuffled_done |= do_shuf

        # 3. Assign highest-priority nearest pending item to each free robot (loop over R=6 only)
        b_idx = torch.arange(self.B, device=self.device)
        for r in range(self.R):
            can_take = (~self.done_mask) & (
                (self.robot_state[:, r] == STATE_IDLE)
                | (self.robot_state[:, r] == STATE_RETURNING_TO_DOCK)
            )
            pending_mask = self.item_status == ITEM_PENDING  # [B, Q]
            r_pos = self.pos[:, r, :].unsqueeze(1)  # [B, 1, 2]
            d2 = (self.item_bay_pos - r_pos).square().sum(dim=-1)  # [B, Q]
            # Score: prioritize higher priority, break ties by closer bay
            score = torch.where(pending_mask, self.item_priority * 100.0 - d2, -1e9)
            best_score, best_q = score.max(dim=1)  # [B]
            best_q = torch.clamp(best_q, min=0, max=self.Q - 1)

            assign = can_take & (best_score > -1e8)
            # Mark item ASSIGNED
            new_status = torch.where(assign, ITEM_ASSIGNED, self.item_status[b_idx, best_q])
            self.item_status[b_idx, best_q] = new_status

            # Update robot assignment
            self.robot_state[:, r] = torch.where(assign, STATE_MOVING_TO_BAY, self.robot_state[:, r])
            self.robot_item[:, r] = torch.where(assign, best_q, self.robot_item[:, r])
            chosen_bay = self.item_bay_pos[b_idx, best_q]
            self.robot_goal[:, r, :] = torch.where(assign.unsqueeze(-1), chosen_bay, self.robot_goal[:, r, :])
            goal_d = torch.sqrt((chosen_bay - self.pos[:, r, :]).square().sum(dim=-1) + 1e-8)
            self.prev_goal_dist[:, r] = torch.where(assign, goal_d, self.prev_goal_dist[:, r])

    def _sense_and_observe(self) -> None:
        """Vectorized 45 cm ultrasonic raycast + Tensor Core aligned observation [B, R, 16]."""
        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)
        sx = self.pos[..., 0] + self.us_offset_x * cos_t  # [B, R]
        sy = self.pos[..., 1] + self.us_offset_x * sin_t  # [B, R]

        ray_ang = self.theta.unsqueeze(-1) + self.us_angles_rel.view(1, 1, self.us_samples)  # [B, R, 5]
        dx = torch.cos(ray_ang)
        dy = torch.sin(ray_ang)

        best_t = torch.full((self.B, self.R, self.us_samples), self.us_max_range, dtype=torch.float32, device=self.device)

        # Arena boundary raycast
        inv_dx = torch.where(dx.abs() > 1e-6, 1.0 / dx, 0.0)
        inv_dy = torch.where(dy.abs() > 1e-6, 1.0 / dy, 0.0)
        ox = sx.unsqueeze(-1)
        oy = sy.unsqueeze(-1)

        tx_wall = torch.where(dx > 1e-6, (self.width_m - ox) * inv_dx, torch.where(dx < -1e-6, -ox * inv_dx, self.us_max_range))
        ty_wall = torch.where(dy > 1e-6, (self.height_m - oy) * inv_dy, torch.where(dy < -1e-6, -oy * inv_dy, self.us_max_range))
        t_wall = torch.minimum(
            torch.where(tx_wall >= 0.0, tx_wall, self.us_max_range),
            torch.where(ty_wall >= 0.0, ty_wall, self.us_max_range),
        )
        best_t = torch.minimum(best_t, t_wall)

        # Static AABB obstacles [B, R, 5, O]
        ox_o = ox.unsqueeze(-1)
        oy_o = oy.unsqueeze(-1)
        inv_dx_o = inv_dx.unsqueeze(-1)
        inv_dy_o = inv_dy.unsqueeze(-1)

        t1x = (self.obs_min[:, 0] - ox_o) * inv_dx_o
        t2x = (self.obs_max[:, 0] - ox_o) * inv_dx_o
        tmin_x = torch.where(dx.unsqueeze(-1).abs() > 1e-6, torch.minimum(t1x, t2x), torch.where((ox_o >= self.obs_min[:, 0]) & (ox_o <= self.obs_max[:, 0]), 0.0, 1e9))
        tmax_x = torch.where(dx.unsqueeze(-1).abs() > 1e-6, torch.maximum(t1x, t2x), torch.where((ox_o >= self.obs_min[:, 0]) & (ox_o <= self.obs_max[:, 0]), self.us_max_range, -1e9))

        t1y = (self.obs_min[:, 1] - oy_o) * inv_dy_o
        t2y = (self.obs_max[:, 1] - oy_o) * inv_dy_o
        tmin_y = torch.where(dy.unsqueeze(-1).abs() > 1e-6, torch.minimum(t1y, t2y), torch.where((oy_o >= self.obs_min[:, 1]) & (oy_o <= self.obs_max[:, 1]), 0.0, 1e9))
        tmax_y = torch.where(dy.unsqueeze(-1).abs() > 1e-6, torch.maximum(t1y, t2y), torch.where((oy_o >= self.obs_min[:, 1]) & (oy_o <= self.obs_max[:, 1]), self.us_max_range, -1e9))

        t_enter = torch.maximum(tmin_x, tmin_y)
        t_exit = torch.minimum(tmax_x, tmax_y)
        hit_obs = (t_enter <= t_exit) & (t_enter >= 0.0) & (t_enter <= self.us_max_range)
        t_obs = torch.where(hit_obs, t_enter, self.us_max_range).min(dim=-1).values
        best_t = torch.minimum(best_t, t_obs)

        # Inter-robot ray-circle intersection [B, R_src, R_other, 5]
        fx = ox.unsqueeze(2) - self.pos[:, :, 0].unsqueeze(1).unsqueeze(-1)  # [B, R, R, 1]
        fy = oy.unsqueeze(2) - self.pos[:, :, 1].unsqueeze(1).unsqueeze(-1)
        dx_r = dx.unsqueeze(2)  # [B, R, 1, 5]
        dy_r = dy.unsqueeze(2)
        b_coef = 2.0 * (fx * dx_r + fy * dy_r)
        c_coef = fx * fx + fy * fy - (self.radius * self.radius)
        disc = b_coef * b_coef - 4.0 * c_coef
        valid_disc = (disc >= 0.0) & (~self.self_mask.unsqueeze(-1))
        sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))
        t_c1 = (-b_coef - sqrt_disc) * 0.5
        t_c2 = (-b_coef + sqrt_disc) * 0.5
        t_c = torch.where((t_c1 >= 0.0) & (t_c1 <= self.us_max_range), t_c1, torch.where((t_c2 >= 0.0) & (t_c2 <= self.us_max_range), t_c2, self.us_max_range))
        t_c = torch.where(valid_disc, t_c, self.us_max_range).min(dim=2).values  # [B, R, 5]
        best_t = torch.minimum(best_t, t_c)

        self.us_rays_buf.copy_(torch.clamp(best_t, min=self.us_min_range, max=self.us_max_range))

        # Nearest neighbor squared distance [B, R]
        diff_rr = self.pos.unsqueeze(2) - self.pos.unsqueeze(1)  # [B, R, R, 2]
        d2_rr = diff_rr.square().sum(dim=-1) + self.self_mask.to(torch.float32) * 1e6
        self.nearest_robot_d2.copy_(d2_rr.min(dim=-1).values)

        # Build [B, R, 16] observation
        target_pos = self.robot_goal
        if self.use_los_waypoint and self.O > 0:
            seg = self.robot_goal - self.pos  # [B, R, 2]
            sx_l = self.pos[..., 0].unsqueeze(-1)
            sy_l = self.pos[..., 1].unsqueeze(-1)
            dx_l = seg[..., 0].unsqueeze(-1)
            dy_l = seg[..., 1].unsqueeze(-1)
            inv_dxl = torch.where(dx_l.abs() > 1e-6, 1.0 / dx_l, 0.0)
            inv_dyl = torch.where(dy_l.abs() > 1e-6, 1.0 / dy_l, 0.0)
            lx1 = (self.obs_inf_min[:, 0] - sx_l) * inv_dxl
            lx2 = (self.obs_inf_max[:, 0] - sx_l) * inv_dxl
            lmin_x = torch.where(dx_l.abs() > 1e-6, torch.minimum(lx1, lx2), torch.where((sx_l >= self.obs_inf_min[:, 0]) & (sx_l <= self.obs_inf_max[:, 0]), 0.0, 1e9))
            lmax_x = torch.where(dx_l.abs() > 1e-6, torch.maximum(lx1, lx2), torch.where((sx_l >= self.obs_inf_min[:, 0]) & (sx_l <= self.obs_inf_max[:, 0]), 1.0, -1e9))
            ly1 = (self.obs_inf_min[:, 1] - sy_l) * inv_dyl
            ly2 = (self.obs_inf_max[:, 1] - sy_l) * inv_dyl
            lmin_y = torch.where(dy_l.abs() > 1e-6, torch.minimum(ly1, ly2), torch.where((sy_l >= self.obs_inf_min[:, 1]) & (sy_l <= self.obs_inf_max[:, 1]), 0.0, 1e9))
            lmax_y = torch.where(dy_l.abs() > 1e-6, torch.maximum(ly1, ly2), torch.where((sy_l >= self.obs_inf_min[:, 1]) & (sy_l <= self.obs_inf_max[:, 1]), 1.0, -1e9))
            lt_enter = torch.maximum(lmin_x, lmin_y)
            lt_exit = torch.minimum(lmax_x, lmax_y)
            blocked = (lt_enter <= lt_exit) & (lt_exit > 0.02) & (lt_enter < 0.98)  # [B, R, O]
            hit_any = blocked.any(dim=-1)  # [B, R]
            t_hit = torch.where(blocked, torch.clamp(lt_enter, min=0.0), 1e9)
            o_idx = t_hit.argmin(dim=-1)  # [B, R]
            corners = self.obs_corners[o_idx]  # [B, R, 4, 2]
            d_pc = torch.sqrt((corners - self.pos.unsqueeze(2)).square().sum(dim=-1) + 1e-8)
            d_cg = torch.sqrt((self.robot_goal.unsqueeze(2) - corners).square().sum(dim=-1) + 1e-8)
            best_c = (d_pc + d_cg).argmin(dim=-1)  # [B, R]
            b_ar = torch.arange(self.B, device=self.device).unsqueeze(1)
            r_ar = torch.arange(self.R, device=self.device).unsqueeze(0)
            wp = corners[b_ar, r_ar, best_c]  # [B, R, 2]
            target_pos = torch.where(hit_any.unsqueeze(-1), wp, self.robot_goal)

        g_vec = target_pos - self.pos
        g_dist = torch.sqrt((self.robot_goal - self.pos).square().sum(dim=-1) + 1e-8)
        g_ang = torch.atan2(g_vec[..., 1], g_vec[..., 0]) - self.theta
        has_goal = (
            (self.robot_state == STATE_MOVING_TO_BAY)
            | (self.robot_state == STATE_MOVING_TO_STATION)
            | (self.robot_state == STATE_RETURNING_TO_DOCK)
        ).to(torch.float32)

        sin_g = torch.sin(g_ang) * has_goal
        cos_g = torch.cos(g_ang) * has_goal
        dist_tanh = torch.tanh(g_dist * 0.5) * has_goal

        # Non-negative [0, 1] dual-rail spike encoding (zero negative drive, quiet open space)
        self.obs_buf[..., :5].copy_(torch.clamp(1.0 - self.us_rays_buf / self.us_max_range, min=0.0, max=1.0))
        self.obs_buf[..., 5].copy_(torch.clamp(sin_g, min=0.0))     # goal_left
        self.obs_buf[..., 6].copy_(torch.clamp(-sin_g, min=0.0))    # goal_right
        self.obs_buf[..., 7].copy_(torch.clamp(cos_g, min=0.0))     # goal_ahead
        self.obs_buf[..., 8].copy_(torch.clamp(-cos_g, min=0.0))    # goal_behind
        self.obs_buf[..., 9].copy_((1.0 - dist_tanh) * has_goal)    # goal_near
        self.obs_buf[..., 10].copy_(dist_tanh)                      # goal_far
        self.obs_buf[..., 11].copy_(torch.clamp(self.v / self.max_v, min=0.0))
        self.obs_buf[..., 12].copy_((self.robot_state == STATE_MOVING_TO_STATION).to(torch.float32))
        nearest_d = torch.sqrt(torch.clamp(self.nearest_robot_d2, min=1e-6))
        self.obs_buf[..., 13].copy_(torch.clamp(1.0 - nearest_d / self.us_max_range, min=0.0, max=1.0))
        self.obs_buf[..., 14].copy_(self.in_collision.to(torch.float32))
        self.obs_buf[..., 15].copy_(has_goal)

    def step(self, cmd_v: torch.Tensor, cmd_w: torch.Tensor) -> torch.Tensor:
        """Advance all B environments by dt using SNN commands [B, R] with zero CPU syncs."""
        return self._compiled_step(cmd_v, cmd_w)

    def _step_impl(self, cmd_v: torch.Tensor, cmd_w: torch.Tensor) -> torch.Tensor:
        active_env = ~self.done_mask
        can_move = active_env.unsqueeze(1) & (
            (self.robot_state == STATE_MOVING_TO_BAY)
            | (self.robot_state == STATE_MOVING_TO_STATION)
            | (self.robot_state == STATE_RETURNING_TO_DOCK)
        )

        # Clamp commands & apply acceleration limits
        tv = torch.where(can_move, torch.clamp(cmd_v, -self.max_v, self.max_v), 0.0)
        tw = torch.where(can_move, torch.clamp(cmd_w, -self.max_w, self.max_w), 0.0)

        self.prev_v.copy_(self.v)
        self.prev_w.copy_(self.w)
        self.v.add_(torch.clamp(tv - self.v, -self.max_dv, self.max_dv))
        self.w.add_(torch.clamp(tw - self.w, -self.max_dw, self.max_dw))

        jerk_step = ((self.v - self.prev_v).abs() / self.max_v + (self.w - self.prev_w).abs() / self.max_w) * can_move.to(torch.float32)
        self.total_jerk.add_(jerk_step.sum(dim=1))
        spin_step = (self.w.abs() / self.max_w) * can_move.to(torch.float32)
        self.total_spin.add_(spin_step.sum(dim=1))
        g_vec_cur = self.robot_goal - self.pos
        g_ang_cur = torch.atan2(g_vec_cur[..., 1], g_vec_cur[..., 0]) - self.theta
        us_clear = (self.us_rays_buf.min(dim=-1).values > 0.25).to(torch.float32)
        align_step = torch.cos(g_ang_cur) * (self.v / self.max_v) * can_move.to(torch.float32) * us_clear
        self.align_accum.add_(align_step.sum(dim=1))

        # Midpoint kinematics
        mid_theta = self.theta + 0.5 * self.w * self.dt
        new_x = self.pos[..., 0] + self.v * torch.cos(mid_theta) * self.dt
        new_y = self.pos[..., 1] + self.v * torch.sin(mid_theta) * self.dt
        new_pos = torch.stack([new_x, new_y], dim=-1)
        new_theta = (self.theta + self.w * self.dt + math.pi) % (2.0 * math.pi) - math.pi

        # Wall / AABB collision check (margin = radius)
        out_bounds = (
            (new_x < self.radius)
            | (new_x > self.width_m - self.radius)
            | (new_y < self.radius)
            | (new_y > self.height_m - self.radius)
        )
        cx = torch.clamp(new_pos[..., 0].unsqueeze(-1), self.obs_min[:, 0], self.obs_max[:, 0])
        cy = torch.clamp(new_pos[..., 1].unsqueeze(-1), self.obs_min[:, 1], self.obs_max[:, 1])
        d2_obs = (new_pos[..., 0].unsqueeze(-1) - cx).square() + (new_pos[..., 1].unsqueeze(-1) - cy).square()
        hit_obs = (d2_obs < (self.radius * self.radius)).any(dim=-1)

        # Inter-robot collision check
        diff_new = new_pos.unsqueeze(2) - self.pos.unsqueeze(1)
        d2_rob = diff_new.square().sum(dim=-1) + self.self_mask.to(torch.float32) * 1e6
        hit_rob = (d2_rob < self.collision_dist_sq).any(dim=-1)

        hit = (out_bounds | hit_obs | hit_rob) & can_move
        new_col_edge = hit & (~self.in_collision)
        self.collisions.add_(new_col_edge.to(torch.float32).sum(dim=1))
        self.in_collision.copy_(hit)

        # Unsafe clearance steps (< 0.20 m)
        unsafe = ((self.nearest_robot_d2 < self.safe_dist_sq) & active_env.unsqueeze(1)).to(torch.float32).sum(dim=1)
        self.unsafe_steps.add_(unsafe)

        # Apply motion if not colliding
        step_dist = torch.sqrt((new_pos - self.pos).square().sum(dim=-1) + 1e-12)
        self.total_dist.add_(torch.where(hit | (~can_move), 0.0, step_dist).sum(dim=1))
        self.pos.copy_(torch.where(hit.unsqueeze(-1), self.pos, new_pos))
        self.v.copy_(torch.where(hit, 0.0, self.v))
        self.theta.copy_(new_theta)

        # Dense progress shaping toward assigned bay/station
        goal_d = torch.sqrt((self.robot_goal - self.pos).square().sum(dim=-1) + 1e-8)
        goal_progress = torch.clamp(self.prev_goal_dist - goal_d, min=-0.1, max=0.2) * (
            (self.robot_state == STATE_MOVING_TO_BAY) | (self.robot_state == STATE_MOVING_TO_STATION)
        ).to(torch.float32)
        self.progress_shaping.add_(goal_progress.sum(dim=1))
        self.prev_goal_dist.copy_(goal_d)

        # State transitions: arrival & dwell timers
        d2_goal = (self.robot_goal - self.pos).square().sum(dim=-1)
        arrived = (d2_goal < self.goal_tol_sq) & can_move

        arr_bay = arrived & (self.robot_state == STATE_MOVING_TO_BAY)
        arr_st = arrived & (self.robot_state == STATE_MOVING_TO_STATION)
        arr_dock = arrived & (self.robot_state == STATE_RETURNING_TO_DOCK)

        self.robot_state = torch.where(arr_bay, STATE_LOADING, self.robot_state)
        self.robot_state = torch.where(arr_st, STATE_UNLOADING, self.robot_state)
        self.robot_state = torch.where(arr_dock, STATE_IDLE, self.robot_state)
        self.robot_dwell = torch.where(arr_bay | arr_st, self.dwell_time, self.robot_dwell)

        # Advance dwell timers
        dwelling = active_env.unsqueeze(1) & ((self.robot_state == STATE_LOADING) | (self.robot_state == STATE_UNLOADING))
        self.robot_dwell.sub_(torch.where(dwelling, self.dt, 0.0))
        dwell_done = dwelling & (self.robot_dwell <= 0.0)

        b_idx = torch.arange(self.B, device=self.device).unsqueeze(1).expand(self.B, self.R)
        q_idx = torch.clamp(self.robot_item, min=0, max=self.Q - 1)

        # Finish LOADING -> MOVING_TO_STATION
        done_load = dwell_done & (self.robot_state == STATE_LOADING)
        st_pos = self.item_st_pos[b_idx, q_idx]
        self.robot_goal = torch.where(done_load.unsqueeze(-1), st_pos, self.robot_goal)
        self.robot_state = torch.where(done_load, STATE_MOVING_TO_STATION, self.robot_state)
        self.prev_goal_dist = torch.where(
            done_load,
            torch.sqrt((st_pos - self.pos).square().sum(dim=-1) + 1e-8),
            self.prev_goal_dist,
        )
        cur_item_st = self.item_status[b_idx, q_idx]
        self.item_status[b_idx, q_idx] = torch.where(done_load, ITEM_PICKED_UP, cur_item_st)

        # Finish UNLOADING -> IDLE (and mark item COMPLETED)
        done_unload = dwell_done & (self.robot_state == STATE_UNLOADING)
        cur_item_st = self.item_status[b_idx, q_idx]
        self.item_status[b_idx, q_idx] = torch.where(done_unload, ITEM_COMPLETED, cur_item_st)
        cur_deliv_t = self.item_deliv_t[b_idx, q_idx]
        self.item_deliv_t[b_idx, q_idx] = torch.where(done_unload, self.sim_time.unsqueeze(1) + self.dt, cur_deliv_t)
        self.robot_state = torch.where(done_unload, STATE_IDLE, self.robot_state)

        # Advance simulation clock & dispatch new tasks
        self.sim_time.add_(torch.where(active_env, self.dt, 0.0))
        self._dispatch_tasks()

        # Check completion
        all_done = ((self.item_status == ITEM_COMPLETED) | (~self.item_valid)).all(dim=1)
        newly_done = all_done & (~self.done_mask)
        self.makespan = torch.where(newly_done, self.sim_time, self.makespan)
        self.done_mask |= all_done

        # Track stall timer
        prog_cnt = (self.item_status >= ITEM_PICKED_UP).sum(dim=1)
        improved = prog_cnt > self.last_progress_count
        self.last_progress_count = torch.where(improved, prog_cnt, self.last_progress_count)
        self.last_progress_time = torch.where(improved, self.sim_time, self.last_progress_time)

        self._sense_and_observe()
        return self.obs_buf

    def compute_fitness(
        self,
        greedy_makespan: torch.Tensor,
        greedy_flow_time: torch.Tensor,
        greedy_dist: torch.Tensor,
        network_complexity: torch.Tensor,
        max_network_budget: float = 400.0,
        safety_weight: float = 0.23,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute normalized 5-term fitness [P, M] -> mean - 0.15 * std [P]."""
        delivered = (self.item_status == ITEM_COMPLETED).sum(dim=1).to(torch.float32)
        picked_up = (self.item_status >= ITEM_PICKED_UP).sum(dim=1).to(torch.float32)
        deliv_ratio = delivered / self.tpl_total_items
        pick_ratio = picked_up / self.tpl_total_items

        # Dense progress gate (with bounded distance-shaping & straight-alignment bootstrap)
        steps_total = (self.sim_time / self.dt).clamp(min=1.0) * self.R
        shaping_norm = torch.clamp(self.progress_shaping / (self.tpl_total_items * 8.0), min=0.0, max=1.0)
        align_norm = torch.clamp(self.align_accum / steps_total, min=0.0, max=1.0)
        r_progress = 0.68 * deliv_ratio + 0.18 * pick_ratio + 0.08 * shaping_norm + 0.06 * align_norm

        # Priority-weighted mean flow time
        flow_i = torch.clamp(self.item_deliv_t - self.item_active_t, min=0.1)
        w_sum = torch.where(self.item_valid, self.item_priority, 0.0).sum(dim=1).clamp(min=1.0)
        weighted_flow = (torch.where(self.item_valid, self.item_priority * flow_i, 0.0).sum(dim=1)) / w_sum

        g_mk = greedy_makespan.repeat(self.P)
        g_fl = greedy_flow_time.repeat(self.P)
        g_ds = greedy_dist.repeat(self.P)

        # Throughput (items/min) normalized against greedy baseline, gated by safety
        elapsed_min = torch.where(self.done_mask, self.makespan, self.sim_time).clamp(min=1.0) / 60.0
        snn_throughput = delivered / elapsed_min
        greedy_throughput = self.tpl_total_items / (g_mk.clamp(min=1.0) / 60.0)
        tp_ratio = torch.clamp(snn_throughput / greedy_throughput.clamp(min=1e-3), max=2.0)

        safety_gate = torch.exp(-0.15 * self.collisions)
        r_speed = safety_gate * (
            0.70 * tp_ratio
            + 0.30 * deliv_ratio * torch.clamp(g_fl / weighted_flow.clamp(min=0.5), max=2.0)
        )

        # Safety penalty: steep in 0-30 collision range + near-misses
        unsafe_frac = torch.clamp(self.unsafe_steps / steps_total, min=0.0, max=1.0)
        col_norm = 1.0 - torch.exp(-self.collisions / 10.0)
        p_safety = 0.75 * torch.clamp(col_norm, min=0.0, max=1.0) + 0.25 * unsafe_frac

        # Effort, smoothness & anti-spinning
        mean_jerk = torch.clamp(self.total_jerk / steps_total, min=0.0, max=1.0)
        mean_spin = torch.clamp(self.total_spin / steps_total, min=0.0, max=1.0)
        p_effort = (
            0.35 * torch.clamp(self.total_dist / (g_ds * 2.0).clamp(min=1.0), min=0.0, max=1.0)
            + 0.35 * mean_jerk
            + 0.30 * mean_spin
        )

        # Network parsimony (Paper Section V-C)
        p_net = torch.clamp(network_complexity / max_network_budget, min=0.0, max=1.0).repeat_interleave(self.M)

        # Anti-immobility gate: prevent dead v=0 elites from beating exploring networks in Epoch 0
        immobile_pen = (self.total_dist < 2.0).to(torch.float32) * 0.08

        total_b = 0.38 * r_progress + 0.28 * r_speed - safety_weight * p_safety - 0.10 * p_effort - 0.01 * p_net - immobile_pen
        total_pm = total_b.view(self.P, self.M)
        fitness_p = total_pm.mean(dim=1) - 0.15 * total_pm.std(dim=1, unbiased=False)

        breakdown = {
            "fitness": fitness_p,
            "r_progress": r_progress.view(self.P, self.M).mean(dim=1),
            "r_speed": r_speed.view(self.P, self.M).mean(dim=1),
            "p_safety": p_safety.view(self.P, self.M).mean(dim=1),
            "p_effort": p_effort.view(self.P, self.M).mean(dim=1),
            "deliv_ratio": deliv_ratio.view(self.P, self.M).mean(dim=1),
            "collisions": self.collisions.view(self.P, self.M).mean(dim=1),
            "makespan": self.makespan.view(self.P, self.M).mean(dim=1),
            "throughput": snn_throughput.view(self.P, self.M).mean(dim=1),
        }
        return fitness_p, breakdown
