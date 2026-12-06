"""GPU-vectorized 2D Warehouse Environment for Option B (Decentralized MAPPO + SNN).

Key differences from Option A (sim/gpu_env.py):
- Zero central task bidder: robots self-assign via local proximity auto-pickup
  (within 0.18 m of a bay with pending items) and auto-dropoff (within 0.18 m
  of the carried item's matching delivery station).
- Dual CTDE GPU tensors:
  - local_obs:    [B, R, 48] (actor input, Tensor Core aligned)
  - global_state: [B, 64]    (centralized critic input, Tensor Core aligned)
- Step-level dense + sparse reward shaping [B, R].
- Runtime hot-deployment (`inject_batch`) and hot-reordering (`reorder_pending`).
- Zero CPU syncs in `step()`, persistent static GPU buffers, `torch.compile`
  with clean fallback.
"""

from __future__ import annotations

import os
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from .batch_queue import generate_random_batches
from .gpu_env import (
    ITEM_COMPLETED,
    ITEM_INACTIVE,
    ITEM_PENDING,
    ITEM_PICKED_UP,
    ScenarioSpec,
)
from .inventory import StorageInventory
from .world_map import WorldMap


DWELL_NONE = 0
DWELL_LOADING = 1
DWELL_UNLOADING = 2


class GPUWarehouseEnvOptionB:
    """Batched [B, R] decentralized warehouse environment on GPU for MAPPO."""

    OBS_DIM = 48
    STATE_DIM = 64
    NUM_BAYS = 5
    NUM_STATIONS = 2
    MAX_ROBOT_SLOTS = 6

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
        device: str = "cuda",
    ):
        if num_robots < 1 or num_robots > self.MAX_ROBOT_SLOTS:
            raise ValueError(f"num_robots must be in [1, {self.MAX_ROBOT_SLOTS}], got {num_robots}.")

        self.B = batch_size
        self.R = num_robots
        self.Q = max_items
        self.dt = dt
        self.max_time = max_time
        self.device = torch.device(device)

        self.world_map = world_map or WorldMap()
        self.inventory = inventory or StorageInventory()
        self.scenarios = scenarios
        self.M = len(scenarios)
        if self.B % self.M != 0:
            raise ValueError(f"batch_size ({self.B}) must be divisible by num_scenarios ({self.M}).")
        self.P = self.B // self.M

        # Physical constants matching Khepera4Robot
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
        self.pickup_radius = 0.18
        self.pickup_radius_sq = self.pickup_radius * self.pickup_radius
        self.bay_occupied_radius_sq = 0.25 * 0.25
        self.safe_clearance = 0.20
        self.safe_dist_sq = self.safe_clearance * self.safe_clearance
        self.collision_dist_sq = (2.0 * self.radius) ** 2

        # Static map geometry tensors
        obs_mins = [[o.min_x, o.min_y] for o in self.world_map.obstacles]
        obs_maxs = [[o.max_x, o.max_y] for o in self.world_map.obstacles]
        self.obs_min = torch.tensor(obs_mins, dtype=torch.float32, device=self.device)  # [O, 2]
        self.obs_max = torch.tensor(obs_maxs, dtype=torch.float32, device=self.device)  # [O, 2]
        self.O = self.obs_min.shape[0]
        self.width_m = float(self.world_map.width_m)
        self.height_m = float(self.world_map.height_m)

        # Sorted bays [5, 2] and stations [2, 2]
        self.bay_ids = sorted(self.world_map.get_bays().keys())
        self.bay_id_to_idx: Dict[str, int] = {bid: i for i, bid in enumerate(self.bay_ids)}
        self.bay_pos = torch.tensor(
            [self.world_map.get_node_pos(bid) for bid in self.bay_ids],
            dtype=torch.float32,
            device=self.device,
        )  # [5, 2]

        self.station_ids = sorted(self.world_map.get_delivery_stations().keys())
        self.station_id_to_idx: Dict[str, int] = {sid: i for i, sid in enumerate(self.station_ids)}
        self.station_pos = torch.tensor(
            [self.world_map.get_node_pos(sid) for sid in self.station_ids],
            dtype=torch.float32,
            device=self.device,
        )  # [2, 2]

        # Precomputed navigation vector grid [7, 2, 60, 80] (5 bays + 2 stations)
        nav_grid_path = os.path.join(os.path.dirname(__file__), "nav_vector_grid.npy")
        if os.path.exists(nav_grid_path):
            nav_arr = np.load(nav_grid_path)
        else:
            nav_arr = np.zeros((7, 2, 60, 80), dtype=np.float32)
        self.nav_vector_grid = torch.from_numpy(nav_arr).to(self.device)  # [7, 2, 60, 80]

        # Ultrasonic relative angles [5]: -90, -45, 0, +45, +90 deg
        angles = np.linspace(-0.5 * math.pi, 0.5 * math.pi, self.us_samples, dtype=np.float32)
        self.us_angles_rel = torch.tensor(angles, dtype=torch.float32, device=self.device)

        # Self-exclusion mask [1, R, R]
        self.self_mask = torch.eye(self.R, dtype=torch.bool, device=self.device).unsqueeze(0)

        # Constant index helpers
        self.b_idx_1d = torch.arange(self.B, device=self.device)
        self.b_idx_2d = self.b_idx_1d.unsqueeze(1).expand(self.B, self.R)
        self.bay_range = torch.arange(self.NUM_BAYS, device=self.device).view(1, 1, self.NUM_BAYS)
        self.st_range = torch.arange(self.NUM_STATIONS, device=self.device).view(1, 1, self.NUM_STATIONS)

        # Persistent static robot state buffers [B, R]
        self.pos = torch.zeros((self.B, self.R, 2), dtype=torch.float32, device=self.device)
        self.theta = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.v = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.w = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_v = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_w = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)

        self.carrying_station_id = torch.full((self.B, self.R), -1, dtype=torch.int64, device=self.device)
        self.carrying_item_idx = torch.full((self.B, self.R), -1, dtype=torch.int64, device=self.device)
        self.robot_dwell = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.robot_dwelling_type = torch.zeros((self.B, self.R), dtype=torch.int64, device=self.device)

        # Potential & stall tracking per robot [B, R]
        self.prev_potential_dist = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_potential_valid = torch.zeros((self.B, self.R), dtype=torch.bool, device=self.device)
        self.best_target_dist = torch.full((self.B, self.R), 1e6, dtype=torch.float32, device=self.device)
        self.robot_last_progress_time = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)

        # Item queue buffers [B, Q]
        self.item_bay_idx = torch.zeros((self.B, self.Q), dtype=torch.int64, device=self.device)
        self.item_st_idx = torch.zeros((self.B, self.Q), dtype=torch.int64, device=self.device)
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

        # Persistent output & scratch buffers
        self.obs_buf = torch.zeros((self.B, self.R, self.OBS_DIM), dtype=torch.float32, device=self.device)
        self.state_buf = torch.zeros((self.B, self.STATE_DIM), dtype=torch.float32, device=self.device)
        self.reward_buf = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.us_rays_buf = torch.zeros((self.B, self.R, self.us_samples), dtype=torch.float32, device=self.device)
        self.nearest_robot_d2 = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.nearest_robot_idx = torch.zeros((self.B, self.R), dtype=torch.int64, device=self.device)
        self.bay_pending_cnt = torch.zeros((self.B, self.NUM_BAYS), dtype=torch.float32, device=self.device)
        self.bay_top_prio = torch.zeros((self.B, self.NUM_BAYS), dtype=torch.float32, device=self.device)

        # Circling detection buffer [B, R]: cumulative time circling, reset when not circling
        self._circ_buffer = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)

        self._build_scenario_templates()
        try:
            self._compiled_step = torch.compile(self._step_impl, mode="default")
        except Exception:
            self._compiled_step = self._step_impl

    def _resolve_bay_idx(self, item_or_bay: str, round_robin: int = 0) -> int:
        if item_or_bay in self.bay_id_to_idx:
            return self.bay_id_to_idx[item_or_bay]
        bays = self.inventory.find_bays_for_item(item_or_bay)
        if not bays:
            raise ValueError(f"No bay found for item '{item_or_bay}'.")
        return self.bay_id_to_idx[bays[round_robin % len(bays)]]

    def _resolve_station_idx(self, station_id: str) -> int:
        if station_id not in self.station_id_to_idx:
            raise ValueError(f"Unknown delivery station '{station_id}'. Valid: {self.station_ids}")
        return self.station_id_to_idx[station_id]

    def _build_scenario_templates(self) -> None:
        """Build deterministic initial states & queues for the M scenarios."""
        init_pos = np.zeros((self.M, self.R, 2), dtype=np.float32)
        init_theta = np.zeros((self.M, self.R), dtype=np.float32)
        init_bay_idx = np.zeros((self.M, self.Q), dtype=np.int64)
        init_st_idx = np.zeros((self.M, self.Q), dtype=np.int64)
        init_bay_pos = np.zeros((self.M, self.Q, 2), dtype=np.float32)
        init_st_pos = np.zeros((self.M, self.Q, 2), dtype=np.float32)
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
                valid_delivery_points=self.station_ids,
                num_batches=sc.num_batches,
                min_items_per_batch=sc.min_items,
                max_items_per_batch=sc.max_items,
                rng=rng,
            )
            for r in range(self.R):
                dx, dy = self.world_map.get_node_pos(dock_ids[r])
                init_pos[m, r] = [dx, dy]
                init_theta[m, r] = math.pi

            q_idx = 0
            for batch in bq.batches:
                for it in batch.items:
                    if q_idx >= self.Q:
                        break
                    b_i = self._resolve_bay_idx(it.item, round_robin=q_idx)
                    s_i = self._resolve_station_idx(it.at_location)
                    init_bay_idx[m, q_idx] = b_i
                    init_st_idx[m, q_idx] = s_i
                    init_bay_pos[m, q_idx] = self.world_map.get_node_pos(self.bay_ids[b_i])
                    init_st_pos[m, q_idx] = self.world_map.get_node_pos(self.station_ids[s_i])
                    init_status[m, q_idx] = ITEM_PENDING
                    init_prio[m, q_idx] = float(max(1, 10 - batch.queue_order))
                    init_act_t[m, q_idx] = 0.0
                    init_valid[m, q_idx] = True
                    q_idx += 1

            if sc.inject_time is not None and sc.inject_items:
                for item_name, loc in sc.inject_items:
                    if q_idx >= self.Q:
                        break
                    b_i = self._resolve_bay_idx(item_name, round_robin=q_idx)
                    s_i = self._resolve_station_idx(loc)
                    init_bay_idx[m, q_idx] = b_i
                    init_st_idx[m, q_idx] = s_i
                    init_bay_pos[m, q_idx] = self.world_map.get_node_pos(self.bay_ids[b_i])
                    init_st_pos[m, q_idx] = self.world_map.get_node_pos(self.station_ids[s_i])
                    init_status[m, q_idx] = ITEM_INACTIVE
                    init_prio[m, q_idx] = 12.0
                    init_act_t[m, q_idx] = float(sc.inject_time)
                    init_valid[m, q_idx] = True
                    q_idx += 1

            if sc.shuffle_time is not None:
                init_shuf_t[m] = float(sc.shuffle_time)

        def _bcast(arr: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
            t = torch.tensor(arr, dtype=dtype, device=self.device).unsqueeze(0)
            return t.expand(self.P, *t.shape[1:]).reshape(self.B, *arr.shape[1:]).contiguous()

        self.tpl_pos = _bcast(init_pos, torch.float32)
        self.tpl_theta = _bcast(init_theta, torch.float32)
        self.tpl_bay_idx = _bcast(init_bay_idx, torch.int64)
        self.tpl_st_idx = _bcast(init_st_idx, torch.int64)
        self.tpl_bay_pos = _bcast(init_bay_pos, torch.float32)
        self.tpl_st_pos = _bcast(init_st_pos, torch.float32)
        self.tpl_status = _bcast(init_status, torch.int64)
        self.tpl_prio = _bcast(init_prio, torch.float32)
        self.tpl_act_t = _bcast(init_act_t, torch.float32)
        self.tpl_valid = _bcast(init_valid, torch.bool)
        self.tpl_shuf_t = _bcast(init_shuf_t, torch.float32)
        self.tpl_total_items = self.tpl_valid.sum(dim=1).to(torch.float32).clamp(min=1.0)

    def reset(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset all B environments in-place and return (local_obs [B, R, 48], global_state [B, 64])."""
        self.pos.copy_(self.tpl_pos)
        self.theta.copy_(self.tpl_theta)
        self.v.zero_()
        self.w.zero_()
        self.prev_v.zero_()
        self.prev_w.zero_()

        self.carrying_station_id.fill_(-1)
        self.carrying_item_idx.fill_(-1)
        self.robot_dwell.zero_()
        self.robot_dwelling_type.fill_(DWELL_NONE)

        self.item_bay_idx.copy_(self.tpl_bay_idx)
        self.item_st_idx.copy_(self.tpl_st_idx)
        self.item_bay_pos.copy_(self.tpl_bay_pos)
        self.item_st_pos.copy_(self.tpl_st_pos)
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

        self._activate_and_shuffle()
        self._update_bay_stats()

        init_dist, init_valid = self._compute_target_potential()
        self.prev_potential_dist.copy_(init_dist)
        self.prev_potential_valid.copy_(init_valid)
        self.best_target_dist.copy_(torch.where(init_valid, init_dist, 1e6))
        self.robot_last_progress_time.zero_()
        self._circ_buffer.zero_()

        self._sense_and_observe()
        return self.obs_buf, self.state_buf

    def _activate_and_shuffle(self) -> None:
        """Activate runtime-injected orders and execute scheduled priority shuffles."""
        activate = (self.item_status == ITEM_INACTIVE) & self.item_valid & (
            self.sim_time.unsqueeze(1) >= self.item_active_t
        )
        self.item_status.copy_(torch.where(activate, ITEM_PENDING, self.item_status))

        do_shuf = (~self.shuffled_done) & (self.sim_time >= self.shuffle_time)
        if_shuf = do_shuf.unsqueeze(1) & (self.item_status == ITEM_PENDING)
        self.item_priority.copy_(torch.where(if_shuf, 15.0 - self.item_priority, self.item_priority))
        self.shuffled_done |= do_shuf

    def _update_bay_stats(self) -> None:
        """Compute pending_count [B, 5] and top_priority [B, 5] for all bays."""
        pending = (self.item_status == ITEM_PENDING) & self.item_valid  # [B, Q]
        # [B, Q, 5]
        bay_match = (self.item_bay_idx.unsqueeze(-1) == self.bay_range) & pending.unsqueeze(-1)
        self.bay_pending_cnt.copy_(bay_match.sum(dim=1).to(torch.float32))
        prios = torch.where(bay_match, self.item_priority.unsqueeze(-1), 0.0)
        self.bay_top_prio.copy_(prios.max(dim=1).values)

    def _compute_target_potential(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute distance [B, R] to nearest pending bay (empty) or target station (carrying)."""
        carrying = self.carrying_station_id >= 0  # [B, R]
        st_idx_safe = torch.clamp(self.carrying_station_id, min=0, max=self.NUM_STATIONS - 1)
        target_st = self.station_pos[st_idx_safe]  # [B, R, 2]
        st_dist = torch.sqrt((target_st - self.pos).square().sum(dim=-1) + 1e-8)

        # Nearest pending bay [B, R, 5]
        bay_d = torch.sqrt((self.bay_pos.view(1, 1, self.NUM_BAYS, 2) - self.pos.unsqueeze(2)).square().sum(dim=-1) + 1e-8)
        has_pending = self.bay_pending_cnt > 0.0  # [B, 5]
        masked_bay_d = torch.where(has_pending.unsqueeze(1), bay_d, 1e6)
        min_bay_d = masked_bay_d.min(dim=-1).values  # [B, R]
        any_pending = has_pending.any(dim=-1, keepdim=True).expand(self.B, self.R)

        pot_dist = torch.where(carrying, st_dist, min_bay_d)
        pot_valid = carrying | any_pending
        return pot_dist, pot_valid

    def _sense_and_observe(self) -> None:
        """Compute local_obs [B, R, 48] and global_state [B, 64] in-place."""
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
        if self.O > 0:
            ox_o = ox.unsqueeze(-1)
            oy_o = oy.unsqueeze(-1)
            inv_dx_o = inv_dx.unsqueeze(-1)
            inv_dy_o = inv_dy.unsqueeze(-1)

            t1x = (self.obs_min[:, 0] - ox_o) * inv_dx_o
            t2x = (self.obs_max[:, 0] - ox_o) * inv_dx_o
            tmin_x = torch.where(
                dx.unsqueeze(-1).abs() > 1e-6,
                torch.minimum(t1x, t2x),
                torch.where((ox_o >= self.obs_min[:, 0]) & (ox_o <= self.obs_max[:, 0]), 0.0, 1e9),
            )
            tmax_x = torch.where(
                dx.unsqueeze(-1).abs() > 1e-6,
                torch.maximum(t1x, t2x),
                torch.where((ox_o >= self.obs_min[:, 0]) & (ox_o <= self.obs_max[:, 0]), self.us_max_range, -1e9),
            )

            t1y = (self.obs_min[:, 1] - oy_o) * inv_dy_o
            t2y = (self.obs_max[:, 1] - oy_o) * inv_dy_o
            tmin_y = torch.where(
                dy.unsqueeze(-1).abs() > 1e-6,
                torch.minimum(t1y, t2y),
                torch.where((oy_o >= self.obs_min[:, 1]) & (oy_o <= self.obs_max[:, 1]), 0.0, 1e9),
            )
            tmax_y = torch.where(
                dy.unsqueeze(-1).abs() > 1e-6,
                torch.maximum(t1y, t2y),
                torch.where((oy_o >= self.obs_min[:, 1]) & (oy_o <= self.obs_max[:, 1]), self.us_max_range, -1e9),
            )

            t_enter = torch.maximum(tmin_x, tmin_y)
            t_exit = torch.minimum(tmax_x, tmax_y)
            hit_obs = (t_enter <= t_exit) & (t_enter >= 0.0) & (t_enter <= self.us_max_range)
            t_obs = torch.where(hit_obs, t_enter, self.us_max_range).min(dim=-1).values
            best_t = torch.minimum(best_t, t_obs)

        # Inter-robot ray-circle intersection [B, R_src, R_other, 5]
        if self.R > 1:
            fx = ox.unsqueeze(2) - self.pos[:, :, 0].unsqueeze(1).unsqueeze(-1)
            fy = oy.unsqueeze(2) - self.pos[:, :, 1].unsqueeze(1).unsqueeze(-1)
            dx_r = dx.unsqueeze(2)
            dy_r = dy.unsqueeze(2)
            b_coef = 2.0 * (fx * dx_r + fy * dy_r)
            c_coef = fx * fx + fy * fy - (self.radius * self.radius)
            disc = b_coef * b_coef - 4.0 * c_coef
            valid_disc = (disc >= 0.0) & (~self.self_mask.unsqueeze(-1))
            sqrt_disc = torch.sqrt(torch.clamp(disc, min=0.0))
            t_c1 = (-b_coef - sqrt_disc) * 0.5
            t_c2 = (-b_coef + sqrt_disc) * 0.5
            t_c = torch.where(
                (t_c1 >= 0.0) & (t_c1 <= self.us_max_range),
                t_c1,
                torch.where((t_c2 >= 0.0) & (t_c2 <= self.us_max_range), t_c2, self.us_max_range),
            )
            t_c = torch.where(valid_disc, t_c, self.us_max_range).min(dim=2).values
            best_t = torch.minimum(best_t, t_c)

        self.us_rays_buf.copy_(torch.clamp(best_t, min=self.us_min_range, max=self.us_max_range))

        # Nearest neighbor squared distance & index [B, R]
        if self.R > 1:
            diff_rr = self.pos.unsqueeze(2) - self.pos.unsqueeze(1)  # [B, R, R, 2]
            d2_rr = diff_rr.square().sum(dim=-1) + self.self_mask.to(torch.float32) * 1e6
            min_d2, min_idx = d2_rr.min(dim=-1)
            self.nearest_robot_d2.copy_(min_d2)
            self.nearest_robot_idx.copy_(min_idx)
        else:
            self.nearest_robot_d2.fill_(1e6)
            self.nearest_robot_idx.zero_()

        # ---- Build local_obs [B, R, 48] ----
        is_carrying = (self.carrying_station_id >= 0).to(torch.float32)  # [B, R]

        # [0:5]: ultrasonic danger rays
        self.obs_buf[..., 0:5].copy_(torch.clamp(1.0 - self.us_rays_buf / self.us_max_range, min=0.0, max=1.0))

        # [5:8]: (v / max_v, w / max_w, is_carrying)
        self.obs_buf[..., 5].copy_(self.v / self.max_v)
        self.obs_buf[..., 6].copy_(self.w / self.max_w)
        self.obs_buf[..., 7].copy_(is_carrying)

        # Sample topological navigation vectors from nav_vector_grid [7, 2, 60, 80]
        # Map (pos_x, pos_y) into normalized coords [-1, 1] for grid_sample
        norm_x = (self.pos[..., 0] / self.width_m) * 2.0 - 1.0
        norm_y = (self.pos[..., 1] / self.height_m) * 2.0 - 1.0
        grid_coords = torch.stack([norm_x, norm_y], dim=-1).view(1, self.B * self.R, 1, 2).expand(7, self.B * self.R, 1, 2)
        # sampled: [7, 2, B*R, 1] -> [B, R, 7, 2]
        sampled_nav = F.grid_sample(self.nav_vector_grid, grid_coords, align_corners=True).squeeze(-1).permute(2, 0, 1).view(self.B, self.R, 7, 2)

        # [8:38]: 5 bays x 6 features
        # Use sampled topological unit direction vectors scaled by min(4.0, straight_dist)
        bay_straight = self.bay_pos.view(1, 1, self.NUM_BAYS, 2) - self.pos.unsqueeze(2)  # [B, R, 5, 2]
        bay_dist = torch.sqrt(bay_straight.square().sum(dim=-1) + 1e-8)
        bay_dist_tanh = torch.tanh(bay_dist * 0.5)

        bay_nav_dir = sampled_nav[..., :5, :]  # [B, R, 5, 2]
        # If sampled nav direction is near zero (e.g. at target), fall back to straight vector
        nav_norm = torch.sqrt(bay_nav_dir.square().sum(dim=-1, keepdim=True) + 1e-8)
        bay_nav_unit = torch.where(nav_norm > 0.1, bay_nav_dir / nav_norm, bay_straight / (bay_dist.unsqueeze(-1) + 1e-6))
        # Scale by straight dist (capped at 4m)
        bay_vec = bay_nav_unit * torch.clamp(bay_dist.unsqueeze(-1), max=4.0)

        cos_e = cos_t.unsqueeze(-1)
        sin_e = sin_t.unsqueeze(-1)
        bay_dx_loc = (bay_vec[..., 0] * cos_e + bay_vec[..., 1] * sin_e) / 4.0
        bay_dy_loc = (-bay_vec[..., 0] * sin_e + bay_vec[..., 1] * cos_e) / 4.0
        bay_pend_norm = torch.clamp(self.bay_pending_cnt / 10.0, min=0.0, max=1.0).unsqueeze(1).expand(self.B, self.R, self.NUM_BAYS)
        bay_prio_norm = (self.bay_top_prio / 15.0).unsqueeze(1).expand(self.B, self.R, self.NUM_BAYS)

        # Occupied flag: any OTHER robot within bay_occupied_radius_sq of bay k
        if self.R > 1:
            # robot_to_bay_d2: [B, R_other, 5]
            r2b_d2 = (self.pos.unsqueeze(2) - self.bay_pos.view(1, 1, self.NUM_BAYS, 2)).square().sum(dim=-1)
            at_bay = r2b_d2 < self.bay_occupied_radius_sq  # [B, R, 5]
            # Exclude self: [B, R_self, R_other, 5]
            other_at_bay = at_bay.unsqueeze(1) & (~self.self_mask.unsqueeze(-1))
            bay_occ = other_at_bay.any(dim=2).to(torch.float32)  # [B, R, 5]
        else:
            bay_occ = torch.zeros((self.B, self.R, self.NUM_BAYS), dtype=torch.float32, device=self.device)

        bay_feats = torch.stack(
            [bay_dx_loc, bay_dy_loc, bay_dist_tanh, bay_pend_norm, bay_prio_norm, bay_occ],
            dim=-1,
        )  # [B, R, 5, 6]
        self.obs_buf[..., 8:38].copy_(bay_feats.reshape(self.B, self.R, 30))

        # [38:46]: 2 stations x 4 features
        st_straight = self.station_pos.view(1, 1, self.NUM_STATIONS, 2) - self.pos.unsqueeze(2)  # [B, R, 2, 2]
        st_dist = torch.sqrt(st_straight.square().sum(dim=-1) + 1e-8)
        st_dist_tanh = torch.tanh(st_dist * 0.5)

        st_nav_dir = sampled_nav[..., 5:, :]  # [B, R, 2, 2]
        st_nav_norm = torch.sqrt(st_nav_dir.square().sum(dim=-1, keepdim=True) + 1e-8)
        st_nav_unit = torch.where(st_nav_norm > 0.1, st_nav_dir / st_nav_norm, st_straight / (st_dist.unsqueeze(-1) + 1e-6))
        st_vec = st_nav_unit * torch.clamp(st_dist.unsqueeze(-1), max=4.0)

        st_dx_loc = (st_vec[..., 0] * cos_e + st_vec[..., 1] * sin_e) / 4.0
        st_dy_loc = (-st_vec[..., 0] * sin_e + st_vec[..., 1] * cos_e) / 4.0
        st_is_target = (self.carrying_station_id.unsqueeze(-1) == self.st_range).to(torch.float32)  # [B, R, 2]

        st_feats = torch.stack([st_dx_loc, st_dy_loc, st_dist_tanh, st_is_target], dim=-1)  # [B, R, 2, 4]
        self.obs_buf[..., 38:46].copy_(st_feats.reshape(self.B, self.R, 8))

        # [46:48]: nearest teammate relative pose (dx_local / 4.0, dy_local / 4.0)
        if self.R > 1:
            mate_pos = self.pos[self.b_idx_2d, self.nearest_robot_idx]  # [B, R, 2]
            mate_vec = mate_pos - self.pos
            self.obs_buf[..., 46].copy_((mate_vec[..., 0] * cos_t + mate_vec[..., 1] * sin_t) / 4.0)
            self.obs_buf[..., 47].copy_((-mate_vec[..., 0] * sin_t + mate_vec[..., 1] * cos_t) / 4.0)
        else:
            self.obs_buf[..., 46:48].zero_()

        # ---- Build global_state [B, 64] ----
        self.state_buf.zero_()
        # [0:36]: 6 robot slots x 6 features
        robot_feats = torch.stack(
            [
                self.pos[..., 0] / self.width_m,
                self.pos[..., 1] / self.height_m,
                cos_t,
                sin_t,
                self.v / self.max_v,
                is_carrying,
            ],
            dim=-1,
        )  # [B, R, 6]
        self.state_buf[:, : self.R * 6].copy_(robot_feats.reshape(self.B, self.R * 6))

        # [36:46]: 5 bays x 2 features
        bay_state = torch.stack(
            [
                torch.clamp(self.bay_pending_cnt / 10.0, min=0.0, max=1.0),
                self.bay_top_prio / 15.0,
            ],
            dim=-1,
        )  # [B, 5, 2]
        self.state_buf[:, 36:46].copy_(bay_state.reshape(self.B, 10))

        # [46:50]: 2 stations x 2 features
        pending_mask = (self.item_status == ITEM_PENDING) & self.item_valid  # [B, Q]
        st_match = (self.item_st_idx.unsqueeze(-1) == self.st_range) & pending_mask.unsqueeze(-1)  # [B, Q, 2]
        st_pending_cnt = torch.clamp(st_match.sum(dim=1).to(torch.float32) / 10.0, min=0.0, max=1.0)  # [B, 2]
        carrying_to_st = (
            (self.carrying_station_id.unsqueeze(-1) == self.st_range).sum(dim=1).to(torch.float32) / 6.0
        )  # [B, 2]
        self.state_buf[:, 46:50].copy_(torch.stack([st_pending_cnt, carrying_to_st], dim=-1).reshape(self.B, 4))

        # [50:56]: global summary
        total_pending = pending_mask.sum(dim=1).to(torch.float32) / float(self.Q)
        total_carrying = is_carrying.sum(dim=1) / float(self.R)
        total_delivered = ((self.item_status == ITEM_COMPLETED) & self.item_valid).sum(dim=1).to(torch.float32) / float(self.Q)
        active_moving = (
            ((~self.done_mask).unsqueeze(1) & (self.robot_dwelling_type == DWELL_NONE) & (self.v.abs() > 0.02))
            .sum(dim=1)
            .to(torch.float32)
            / float(self.R)
        )
        self.state_buf[:, 50].copy_(total_pending)
        self.state_buf[:, 51].copy_(total_carrying)
        self.state_buf[:, 52].copy_(total_delivered)
        self.state_buf[:, 53].copy_(self.sim_time / self.max_time)
        self.state_buf[:, 54].copy_(active_moving)
        self.state_buf[:, 55].copy_(torch.clamp(self.collisions / 20.0, min=0.0, max=1.0))

    def step(
        self, cmd_v: torch.Tensor, cmd_w: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance all B environments by dt.

        Returns (local_obs [B, R, 48], global_state [B, 64], rewards [B, R], dones [B], info).
        Zero CPU syncs inside hot loop.
        """
        return self._compiled_step(cmd_v, cmd_w)

    def _step_impl(
        self, cmd_v: torch.Tensor, cmd_w: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        active_env = ~self.done_mask  # [B]
        can_move = active_env.unsqueeze(1) & (self.robot_dwelling_type == DWELL_NONE)  # [B, R]

        # Clamp commands & apply acceleration limits
        tv = torch.where(can_move, torch.clamp(cmd_v, -self.max_v, self.max_v), 0.0)
        tw = torch.where(can_move, torch.clamp(cmd_w, -self.max_w, self.max_w), 0.0)

        self.prev_v.copy_(self.v)
        self.prev_w.copy_(self.w)
        self.v.copy_(torch.where(can_move, self.v + torch.clamp(tv - self.v, -self.max_dv, self.max_dv), 0.0))
        self.w.copy_(torch.where(can_move, self.w + torch.clamp(tw - self.w, -self.max_dw, self.max_dw), 0.0))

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
        if self.O > 0:
            cx = torch.clamp(new_pos[..., 0].unsqueeze(-1), self.obs_min[:, 0], self.obs_max[:, 0])
            cy = torch.clamp(new_pos[..., 1].unsqueeze(-1), self.obs_min[:, 1], self.obs_max[:, 1])
            d2_obs = (new_pos[..., 0].unsqueeze(-1) - cx).square() + (new_pos[..., 1].unsqueeze(-1) - cy).square()
            hit_obs = (d2_obs < (self.radius * self.radius)).any(dim=-1)
        else:
            hit_obs = torch.zeros((self.B, self.R), dtype=torch.bool, device=self.device)

        if self.R > 1:
            diff_new = new_pos.unsqueeze(2) - new_pos.unsqueeze(1)
            d2_rob = diff_new.square().sum(dim=-1) + self.self_mask.to(torch.float32) * 1e6
            hit_rob = (d2_rob < self.collision_dist_sq).any(dim=-1)
        else:
            hit_rob = torch.zeros((self.B, self.R), dtype=torch.bool, device=self.device)

        hit = (out_bounds | hit_obs | hit_rob) & can_move
        new_col_edge = hit & (~self.in_collision)
        ongoing_col = hit & self.in_collision
        self.collisions.add_(new_col_edge.to(torch.float32).sum(dim=1))
        self.in_collision.copy_(hit)

        # Near-miss clearance (< 0.20 m)
        near_miss = (self.nearest_robot_d2 < self.safe_dist_sq) & active_env.unsqueeze(1)
        self.unsafe_steps.add_(near_miss.to(torch.float32).sum(dim=1))

        # Apply motion if not colliding
        step_dist = torch.sqrt((new_pos - self.pos).square().sum(dim=-1) + 1e-12)
        self.total_dist.add_(torch.where(hit | (~can_move), 0.0, step_dist).sum(dim=1))
        self.pos.copy_(torch.where(hit.unsqueeze(-1), self.pos, new_pos))
        self.v.copy_(torch.where(hit, 0.0, self.v))
        self.theta.copy_(new_theta)

        # ---- Zero-bidder Self-Assignment: Auto-Pickup & Auto-Dropoff ----
        newly_picked_up = torch.zeros((self.B, self.R), dtype=torch.bool, device=self.device)

        # Auto-pickup: loop over R (<=6) to guarantee atomic item claims without CPU syncs
        for r in range(self.R):
            can_pickup = (
                active_env
                & (self.carrying_station_id[:, r] == -1)
                & (self.robot_dwelling_type[:, r] == DWELL_NONE)
            )
            r_pos = self.pos[:, r, :].unsqueeze(1)  # [B, 1, 2]
            d2_bays = (self.bay_pos.unsqueeze(0) - r_pos).square().sum(dim=-1)  # [B, 5]
            near_bay = d2_bays <= self.pickup_radius_sq  # [B, 5]

            pending_mask = (self.item_status == ITEM_PENDING) & self.item_valid  # [B, Q]
            item_near = near_bay[self.b_idx_1d.unsqueeze(1), self.item_bay_idx]  # [B, Q]
            eligible = pending_mask & item_near  # [B, Q]

            score = torch.where(eligible, self.item_priority, -1e9)
            best_score, best_q = score.max(dim=1)  # [B]
            best_q = torch.clamp(best_q, min=0, max=self.Q - 1)
            claim = can_pickup & (best_score > -1e8)

            # Atomically mark claimed item ITEM_PICKED_UP
            cur_st = self.item_status[self.b_idx_1d, best_q]
            self.item_status[self.b_idx_1d, best_q] = torch.where(claim, ITEM_PICKED_UP, cur_st)

            self.carrying_item_idx[:, r] = torch.where(claim, best_q, self.carrying_item_idx[:, r])
            claimed_station = self.item_st_idx[self.b_idx_1d, best_q]
            self.carrying_station_id[:, r] = torch.where(claim, claimed_station, self.carrying_station_id[:, r])
            self.robot_dwelling_type[:, r] = torch.where(claim, DWELL_LOADING, self.robot_dwelling_type[:, r])
            self.robot_dwell[:, r] = torch.where(claim, self.dwell_time, self.robot_dwell[:, r])
            newly_picked_up[:, r] = claim

        # Auto-dropoff start: carrying robot within 0.18m of matching station
        carrying = self.carrying_station_id >= 0
        st_idx_safe = torch.clamp(self.carrying_station_id, min=0, max=self.NUM_STATIONS - 1)
        target_st_pos = self.station_pos[st_idx_safe]  # [B, R, 2]
        d2_st = (target_st_pos - self.pos).square().sum(dim=-1)
        start_unload = (
            active_env.unsqueeze(1)
            & carrying
            & (self.robot_dwelling_type == DWELL_NONE)
            & (d2_st <= self.pickup_radius_sq)
        )
        self.robot_dwelling_type.copy_(torch.where(start_unload, DWELL_UNLOADING, self.robot_dwelling_type))
        self.robot_dwell.copy_(torch.where(start_unload, self.dwell_time, self.robot_dwell))

        # Advance dwell timers
        dwelling = active_env.unsqueeze(1) & (self.robot_dwelling_type != DWELL_NONE)
        self.robot_dwell.sub_(torch.where(dwelling, self.dt, 0.0))
        dwell_done = dwelling & (self.robot_dwell <= 1e-5)

        done_load = dwell_done & (self.robot_dwelling_type == DWELL_LOADING)
        done_unload = dwell_done & (self.robot_dwelling_type == DWELL_UNLOADING)

        # Complete loading dwell
        self.robot_dwelling_type.copy_(torch.where(done_load, DWELL_NONE, self.robot_dwelling_type))
        self.robot_dwell.copy_(torch.where(done_load, 0.0, self.robot_dwell))

        # Complete unloading dwell -> ITEM_COMPLETED (loop over R <= 6 to prevent duplicate-index overwrite collision)
        for r in range(self.R):
            r_done_unload = done_unload[:, r]
            q_r = self.carrying_item_idx[:, r].clamp(min=0, max=self.Q - 1)
            cur_item_st = self.item_status[self.b_idx_1d, q_r]
            self.item_status[self.b_idx_1d, q_r] = torch.where(r_done_unload, ITEM_COMPLETED, cur_item_st)
            cur_deliv_t = self.item_deliv_t[self.b_idx_1d, q_r]
            self.item_deliv_t[self.b_idx_1d, q_r] = torch.where(
                r_done_unload, self.sim_time + self.dt, cur_deliv_t
            )

        q_idx_safe = torch.clamp(self.carrying_item_idx, min=0, max=self.Q - 1)
        deliv_prio = self.item_priority[self.b_idx_2d, q_idx_safe]

        self.carrying_station_id.copy_(torch.where(done_unload, -1, self.carrying_station_id))
        self.carrying_item_idx.copy_(torch.where(done_unload, -1, self.carrying_item_idx))
        self.robot_dwelling_type.copy_(torch.where(done_unload, DWELL_NONE, self.robot_dwelling_type))
        self.robot_dwell.copy_(torch.where(done_unload, 0.0, self.robot_dwell))

        # Advance simulation clock & activate/shuffle dynamic orders
        self.sim_time.add_(torch.where(active_env, self.dt, 0.0))
        self._activate_and_shuffle()
        self._update_bay_stats()

        # ---- Step-level Reward Shaping [B, R] ----
        cur_pot_dist, cur_pot_valid = self._compute_target_potential()
        state_switched = newly_picked_up | done_unload
        pot_progress = torch.where(
            active_env.unsqueeze(1)
            & self.prev_potential_valid
            & cur_pot_valid
            & (~state_switched)
            & (self.robot_dwelling_type == DWELL_NONE),
            torch.clamp(self.prev_potential_dist - cur_pot_dist, min=-0.1, max=0.2),
            0.0,
        )
        self.prev_potential_dist.copy_(cur_pot_dist)
        self.prev_potential_valid.copy_(cur_pot_valid)

        # Per-robot circling / stall tracking
        improved_target = cur_pot_valid & (cur_pot_dist < self.best_target_dist - 0.15)
        reset_progress = newly_picked_up | done_unload | improved_target | (self.robot_dwelling_type != DWELL_NONE)
        self.best_target_dist.copy_(
            torch.where(
                state_switched,
                torch.where(cur_pot_valid, cur_pot_dist, 1e6),
                torch.where(improved_target, cur_pot_dist, self.best_target_dist),
            )
        )
        self.robot_last_progress_time.copy_(
            torch.where(reset_progress, self.sim_time.unsqueeze(1), self.robot_last_progress_time)
        )
        # Stall detection: reduced from 10s to 3s for faster credit assignment
        stalled_3s = active_env.unsqueeze(1) & ((self.sim_time.unsqueeze(1) - self.robot_last_progress_time) > 3.0)

        # Spin without progress: |w| > 1.5 AND |v| < 0.08
        spin_no_prog = (
            active_env.unsqueeze(1)
            & (self.robot_dwelling_type == DWELL_NONE)
            & (self.w.abs() > 1.5)
            & (self.v.abs() < 0.08)
        )

        # Progressive circling penalty: sustained same-direction rotation with low forward speed
        # Detects robots that spin in place for > 0.5s (10 steps) even if w varies slightly
        sustained_circ = (
            active_env.unsqueeze(1)
            & (self.robot_dwelling_type == DWELL_NONE)
            & (self.v.abs() < 0.10)
            & (self.w.abs() > 0.8)
        )
        self._circ_buffer.add_(sustained_circ.to(torch.float32) * self.dt)
        # Reset circling buffer when not circling
        self._circ_buffer *= (~sustained_circ).to(torch.float32)
        # Progressive penalty kicks in after 0.5s of circling
        r_circ_prog = torch.clamp(self._circ_buffer - 0.5, min=0.0) * 0.1

        # Assemble rewards
        r_pickup = newly_picked_up.to(torch.float32) * 1.5
        r_delivery = torch.where(done_unload, 3.0 + 0.3 * deliv_prio, 0.0)
        r_team_tp = done_unload.sum(dim=1, keepdim=True).to(torch.float32) * 1.0
        r_potential = pot_progress * 1.0
        r_col = new_col_edge.to(torch.float32) * (-1.5) + ongoing_col.to(torch.float32) * (-0.3)
        r_nearmiss = near_miss.to(torch.float32) * (-0.01)
        r_stall = stalled_3s.to(torch.float32) * (-0.1)
        r_spin = spin_no_prog.to(torch.float32) * (-0.5)

        step_rewards = (
            r_pickup + r_delivery + r_team_tp + r_potential + r_col + r_nearmiss + r_stall + r_spin
        )
        self.reward_buf.copy_(torch.where(active_env.unsqueeze(1), step_rewards, 0.0))

        # Check completion
        all_done = ((self.item_status == ITEM_COMPLETED) | (~self.item_valid)).all(dim=1)
        timed_out = self.sim_time >= self.max_time
        env_done = all_done | timed_out
        newly_done = all_done & (~self.done_mask)
        self.makespan.copy_(torch.where(newly_done, self.sim_time, self.makespan))
        self.done_mask.copy_(self.done_mask | env_done)

        self._sense_and_observe()
        return self.obs_buf, self.state_buf, self.reward_buf, self.done_mask, {}

    @torch.no_grad()
    def inject_batch(
        self,
        items_spec: Sequence[Tuple[str, str]],
        priority: float = 10.0,
        env_indices: Optional[torch.Tensor] = None,
    ) -> int:
        """Hot-deploy new (item_or_bay, station_id) orders onto a running environment."""
        if not items_spec:
            return 0
        if env_indices is None:
            env_idx = self.b_idx_1d
        else:
            env_idx = env_indices.to(device=self.device, dtype=torch.int64)

        injected = 0
        for item_or_bay, station_id in items_spec:
            b_i = self._resolve_bay_idx(item_or_bay, round_robin=injected)
            s_i = self._resolve_station_idx(station_id)
            bay_xy = self.bay_pos[b_i]
            st_xy = self.station_pos[s_i]

            free_mask = ~self.item_valid[env_idx]  # [K, Q]
            has_free = free_mask.any(dim=1)
            if not bool(has_free.any().item()):
                break
            slot_idx = free_mask.to(torch.int64).argmax(dim=1)
            target_envs = env_idx[has_free]
            target_slots = slot_idx[has_free]

            self.item_bay_idx[target_envs, target_slots] = b_i
            self.item_st_idx[target_envs, target_slots] = s_i
            self.item_bay_pos[target_envs, target_slots] = bay_xy
            self.item_st_pos[target_envs, target_slots] = st_xy
            self.item_status[target_envs, target_slots] = ITEM_PENDING
            self.item_priority[target_envs, target_slots] = float(priority)
            self.item_active_t[target_envs, target_slots] = self.sim_time[target_envs]
            self.item_deliv_t[target_envs, target_slots] = self.max_time
            self.item_valid[target_envs, target_slots] = True
            self.done_mask[target_envs] = False
            injected += 1

        self._update_bay_stats()
        self._sense_and_observe()
        return injected

    @torch.no_grad()
    def reorder_pending(
        self,
        priority_fn: Optional[Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        new_priorities: Optional[Union[float, torch.Tensor]] = None,
        reverse: bool = True,
        env_indices: Optional[torch.Tensor] = None,
    ) -> None:
        """Hot-reorder priorities of pending items on a running environment."""
        pending = (self.item_status == ITEM_PENDING) & self.item_valid
        if env_indices is not None:
            mask_env = torch.zeros((self.B,), dtype=torch.bool, device=self.device)
            mask_env[env_indices.to(device=self.device, dtype=torch.int64)] = True
            pending = pending & mask_env.unsqueeze(1)

        if priority_fn is not None:
            updated = priority_fn(self.item_priority, self.item_bay_idx, self.item_st_idx, self.item_status)
        elif new_priorities is not None:
            if isinstance(new_priorities, (int, float)):
                updated = torch.full_like(self.item_priority, float(new_priorities))
            else:
                updated = new_priorities.to(device=self.device, dtype=torch.float32)
                if updated.dim() == 1:
                    updated = updated.unsqueeze(0).expand(self.B, self.Q)
        elif reverse:
            updated = 15.0 - self.item_priority
        else:
            return

        self.item_priority.copy_(torch.where(pending, updated, self.item_priority))
        self._update_bay_stats()
        self._sense_and_observe()

    @torch.no_grad()
    def get_metrics(self) -> Dict[str, torch.Tensor]:
        """Compute episode metrics on demand (outside the hot step loop)."""
        delivered = ((self.item_status == ITEM_COMPLETED) & self.item_valid).sum(dim=1).to(torch.float32)
        picked_up = ((self.item_status >= ITEM_PICKED_UP) & self.item_valid).sum(dim=1).to(torch.float32)
        total_valid = self.item_valid.sum(dim=1).to(torch.float32).clamp(min=1.0)
        return {
            "delivered": delivered,
            "picked_up": picked_up,
            "total_items": total_valid,
            "deliv_ratio": delivered / total_valid,
            "collisions": self.collisions.clone(),
            "unsafe_steps": self.unsafe_steps.clone(),
            "makespan": self.makespan.clone(),
            "sim_time": self.sim_time.clone(),
            "total_dist": self.total_dist.clone(),
        }
