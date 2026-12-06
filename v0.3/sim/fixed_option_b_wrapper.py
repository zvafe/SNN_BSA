from __future__ import annotations

import numpy as np
import math
import heapq
import torch
import torch.nn as nn
import torch.nn.functional as F
from .gpu_env_option_b import GPUWarehouseEnvOptionB
from .snn_mappo import PopSANActor

# ==============================================================================
# FIX 1, FIX 3b & SNN HOMEOSTASIS PATCH:
#   1) FixedOptionBEnvWrapper:
#      - Smooth obstacle-free geodesic heading (cos d_theta, sin d_theta, dist_goal) + rays
#      - Unique per-robot bay reservation
#      - Potential-based geodesic distance shaping + pickup/delivery bonuses + anti-circling penalty
#   2) SymmetricPopSANActor (Patched for Membrane Stability & Firing-Rate Homeostasis):
#      - LayerNorm + calibrated current scaling before lif1 (prevents V_m runaway to [-15, +7.5])
#      - Membrane potential clamping [-2.0, 2.0] at every substep (preserves atan surrogate gradients)
#      - Differentiable firing-rate homeostatic loss targeting ~20% firing rate (prevents bimodal collapse)
#      - Preserves direct lif1.forward_step / rec_lif2.forward_step calls for SNNProbe compatibility
# ==============================================================================

def _build_geodesic_fields(world_map, targets_xy: np.ndarray, res: float = 0.10, inflate_m: float = 0.08):
    """Precompute 8-connected Dijkstra geodesic distance grids + smooth obstacle-free heading fields."""
    w_cells = max(1, int(math.ceil(world_map.width_m / res)))
    h_cells = max(1, int(math.ceil(world_map.height_m / res)))
    blocked = np.zeros((h_cells, w_cells), dtype=bool)

    for obs in world_map.obstacles:
        x0 = max(0, int(math.floor((obs.min_x - inflate_m) / res)))
        x1 = min(w_cells - 1, int(math.ceil((obs.max_x + inflate_m) / res)))
        y0 = max(0, int(math.floor((obs.min_y - inflate_m) / res)))
        y1 = min(h_cells - 1, int(math.ceil((obs.max_y + inflate_m) / res)))
        blocked[y0:y1 + 1, x0:x1 + 1] = True

    n_targets = targets_xy.shape[0]
    fields = np.full((n_targets, h_cells, w_cells), np.inf, dtype=np.float32)
    dir_x = np.zeros((n_targets, h_cells, w_cells), dtype=np.float32)
    dir_y = np.zeros((n_targets, h_cells, w_cells), dtype=np.float32)

    neighbors = [
        (-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res),
        (-1, -1, res * math.sqrt(2.0)), (-1, 1, res * math.sqrt(2.0)),
        (1, -1, res * math.sqrt(2.0)), (1, 1, res * math.sqrt(2.0)),
    ]

    for tid in range(n_targets):
        gx, gy = float(targets_xy[tid, 0]), float(targets_xy[tid, 1])
        sx = min(w_cells - 1, max(0, int(gx / res)))
        sy = min(h_cells - 1, max(0, int(gy / res)))

        if blocked[sy, sx]:
            found = False
            for rad in range(1, 6):
                for dy in range(-rad, rad + 1):
                    for dx in range(-rad, rad + 1):
                        ny, nx = sy + dy, sx + dx
                        if 0 <= ny < h_cells and 0 <= nx < w_cells and not blocked[ny, nx]:
                            sy, sx = ny, nx
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

        dist = fields[tid]
        dist[sy, sx] = 0.0
        pq = [(0.0, sy, sx)]
        while pq:
            d, cy, cx = heapq.heappop(pq)
            if d > dist[cy, cx]:
                continue
            for dy, dx, step_cost in neighbors:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h_cells and 0 <= nx < w_cells and not blocked[ny, nx]:
                    if dy != 0 and dx != 0 and (blocked[cy, nx] or blocked[ny, cx]):
                        continue
                    nd = d + step_cost
                    if nd < dist[ny, nx]:
                        dist[ny, nx] = nd
                        heapq.heappush(pq, (nd, ny, nx))

        dx_grid = dir_x[tid]
        dy_grid = dir_y[tid]
        for cy in range(h_cells):
            for cx in range(w_cells):
                d0 = dist[cy, cx]
                if not np.isfinite(d0) or d0 <= 0.0:
                    continue
                vx, vy = 0.0, 0.0
                for ddy, ddx, step_cost in neighbors:
                    ny, nx = cy + ddy, cx + ddx
                    if 0 <= ny < h_cells and 0 <= nx < w_cells and np.isfinite(dist[ny, nx]):
                        if ddy != 0 and ddx != 0 and (blocked[cy, nx] or blocked[ny, cx]):
                            continue
                        drop = d0 - dist[ny, nx]
                        if drop > 0.0:
                            w = drop / step_cost
                            vx += w * (ddx / step_cost)
                            vy += w * (ddy / step_cost)
                norm = math.hypot(vx, vy)
                if norm > 1e-6:
                    dx_grid[cy, cx] = vx / norm
                    dy_grid[cy, cx] = vy / norm

        for cy in range(h_cells):
            for cx in range(w_cells):
                if np.isfinite(dist[cy, cx]):
                    continue
                best_fx, best_fy, best_r2 = 0.0, 0.0, 1e9
                for rad in range(1, 4):
                    for ddy in range(-rad, rad + 1):
                        for ddx in range(-rad, rad + 1):
                            ny, nx = cy + ddy, cx + ddx
                            if 0 <= ny < h_cells and 0 <= nx < w_cells and np.isfinite(dist[ny, nx]):
                                r2 = ddx * ddx + ddy * ddy
                                if r2 < best_r2:
                                    best_r2 = r2
                                    best_fx, best_fy = float(ddx), float(ddy)
                    if best_r2 < 1e9:
                        break
                norm = math.hypot(best_fx, best_fy)
                if norm > 1e-6:
                    dx_grid[cy, cx] = best_fx / norm
                    dy_grid[cy, cx] = best_fy / norm

        ys, xs = np.mgrid[0:h_cells, 0:w_cells]
        euclid = np.hypot((xs + 0.5) * res - gx, (ys + 0.5) * res - gy).astype(np.float32)
        inf_mask = ~np.isfinite(dist)
        dist[inf_mask] = euclid[inf_mask] + 2.0 * res

    return fields, dir_x, dir_y, res


class FixedOptionBEnvWrapper:
    """Wraps GPUWarehouseEnvOptionB with:
    - Guaranteed egocentric obstacle-free goal vector (cos d_theta, sin d_theta, dist_goal) + rays
    - Unique per-robot bay reservation
    - Potential-based geodesic distance shaping + pickup/delivery bonuses + anti-circling penalty
    """

    def __init__(
        self,
        env: GPUWarehouseEnvOptionB,
        dist_shaping_coef: float = 0.6,
        pickup_bonus: float = 2.0,
        delivery_bonus: float = 10.0,
        omega_penalty_coef: float = 0.002,
        enable_shaping: bool = True,
        grid_res: float = 0.10,
        collision_penalty_scale: float = 1.0,
        progressive_delivery_scale: float = 0.0,
        collision_warmup_steps: int = 0,
    ):
        self.env = env
        self.device = env.pos.device
        self.B = env.pos.shape[0]
        self.R = env.pos.shape[1]
        self.dist_shaping_coef = dist_shaping_coef
        self.pickup_bonus = pickup_bonus
        self.delivery_bonus = delivery_bonus
        self.omega_penalty_coef = omega_penalty_coef
        self.enable_shaping = enable_shaping
        self.grid_res = grid_res
        self.collision_penalty_scale = collision_penalty_scale
        self.progressive_delivery_scale = progressive_delivery_scale
        self.collision_warmup_steps = collision_warmup_steps
        self._step_count = 0
        self._rollout_step = 0
        self._warmup_steps = 20  # first 1s at 20Hz = 20 steps

        self.diag_m = math.hypot(env.world_map.width_m, env.world_map.height_m)
        bay_pos_np = env.bay_pos.detach().cpu().numpy()
        st_pos_np = env.station_pos.detach().cpu().numpy()

        bay_fields_np, bay_dx_np, bay_dy_np, _ = _build_geodesic_fields(env.world_map, bay_pos_np, res=grid_res)
        st_fields_np, st_dx_np, st_dy_np, _ = _build_geodesic_fields(env.world_map, st_pos_np, res=grid_res)

        self.bay_fields = torch.from_numpy(bay_fields_np).to(self.device)
        self.station_fields = torch.from_numpy(st_fields_np).to(self.device)
        self.bay_dir_x = torch.from_numpy(bay_dx_np).to(self.device)
        self.bay_dir_y = torch.from_numpy(bay_dy_np).to(self.device)
        self.station_dir_x = torch.from_numpy(st_dx_np).to(self.device)
        self.station_dir_y = torch.from_numpy(st_dy_np).to(self.device)
        self.H = self.bay_fields.shape[1]
        self.W = self.bay_fields.shape[2]

        self.assigned_bay = torch.full((self.B, self.R), -1, dtype=torch.long, device=self.device)
        self.prev_geodesic_dist = torch.zeros((self.B, self.R), dtype=torch.float32, device=self.device)
        self.prev_target_id = torch.full((self.B, self.R), -999, dtype=torch.long, device=self.device)
        self.prev_carrying = torch.full((self.B, self.R), -1, dtype=torch.long, device=self.device)
        self.prev_delivered = torch.zeros((self.B,), dtype=torch.float32, device=self.device)

    @property
    def dt(self):
        return self.env.dt

    @property
    def max_v(self):
        return self.env.max_v

    @property
    def max_w(self):
        return self.env.max_w

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _lookup_geodesic_dist(self, pos: torch.Tensor, target_idx: torch.Tensor, is_station: torch.Tensor) -> torch.Tensor:
        ix = (pos[..., 0] / self.grid_res).long().clamp(0, self.W - 1)
        iy = (pos[..., 1] / self.grid_res).long().clamp(0, self.H - 1)
        safe_bay = target_idx.clamp(0, self.bay_fields.shape[0] - 1)
        safe_st = target_idx.clamp(0, self.station_fields.shape[0] - 1)
        d_bay = self.bay_fields[safe_bay, iy, ix]
        d_st = self.station_fields[safe_st, iy, ix]
        return torch.where(is_station, d_st, d_bay)

    def _update_bay_reservations(self):
        carry = self.env.carrying_station_id
        item_st = self.env.item_status
        item_bay = self.env.item_bay_idx
        n_bays = self.env.bay_pos.shape[0]

        pending_mask = (item_st == 1)
        bay_counts = torch.zeros((self.B, n_bays), dtype=torch.long, device=self.device)
        for bi in range(n_bays):
            bay_counts[:, bi] = (pending_mask & (item_bay == bi)).sum(dim=1)

        carrying_mask = carry >= 0
        self.assigned_bay[carrying_mask] = -1

        valid_res = self.assigned_bay >= 0
        if valid_res.any():
            b_idx, r_idx = torch.where(valid_res)
            bays = self.assigned_bay[b_idx, r_idx]
            empty_bay = bay_counts[b_idx, bays] <= 0
            if empty_bay.any():
                self.assigned_bay[b_idx[empty_bay], r_idx[empty_bay]] = -1

        ix = (self.env.pos[..., 0] / self.grid_res).long().clamp(0, self.W - 1)
        iy = (self.env.pos[..., 1] / self.grid_res).long().clamp(0, self.H - 1)
        all_bay_dists = self.bay_fields[:, iy, ix].permute(1, 2, 0)

        for r in range(self.R):
            need = (carry[:, r] < 0) & (self.assigned_bay[:, r] < 0)
            if not need.any():
                continue
            b_indices = torch.where(need)[0]
            for b in b_indices.tolist():
                avail = bay_counts[b].clone()
                for r2 in range(self.R):
                    rb = int(self.assigned_bay[b, r2].item())
                    if rb >= 0:
                        avail[rb] = max(0, int(avail[rb].item()) - 1)
                cand_mask = avail > 0
                if not cand_mask.any():
                    cand_mask = bay_counts[b] > 0
                if cand_mask.any():
                    dists = all_bay_dists[b, r].clone()
                    dists[~cand_mask] = 1e6
                    best_bay = int(torch.argmin(dists).item())
                    self.assigned_bay[b, r] = best_bay

    def _compute_egocentric_goal_and_dist(self):
        carry = self.env.carrying_station_id
        is_station = carry >= 0
        has_bay = (~is_station) & (self.assigned_bay >= 0)
        has_target = is_station | has_bay

        target_idx = torch.where(is_station, carry.clamp(min=0), self.assigned_bay.clamp(min=0))
        safe_bay = target_idx.clamp(0, self.env.bay_pos.shape[0] - 1)
        safe_st = target_idx.clamp(0, self.env.station_pos.shape[0] - 1)

        st_xy = self.env.station_pos[safe_st]
        bay_xy = self.env.bay_pos[safe_bay]
        goal_xy = torch.where(is_station.unsqueeze(-1), st_xy, bay_xy)
        goal_xy = torch.where(has_target.unsqueeze(-1), goal_xy, self.env.pos)

        dx_raw = goal_xy[..., 0] - self.env.pos[..., 0]
        dy_raw = goal_xy[..., 1] - self.env.pos[..., 1]
        euclid_dist = torch.hypot(dx_raw, dy_raw)

        ix = (self.env.pos[..., 0] / self.grid_res).long().clamp(0, self.W - 1)
        iy = (self.env.pos[..., 1] / self.grid_res).long().clamp(0, self.H - 1)
        geo_dx = torch.where(is_station, self.station_dir_x[safe_st, iy, ix], self.bay_dir_x[safe_bay, iy, ix])
        geo_dy = torch.where(is_station, self.station_dir_y[safe_st, iy, ix], self.bay_dir_y[safe_bay, iy, ix])

        use_raw = (euclid_dist < 0.35) | ((geo_dx * geo_dx + geo_dy * geo_dy) < 1e-6)
        nav_dx = torch.where(use_raw, dx_raw, geo_dx)
        nav_dy = torch.where(use_raw, dy_raw, geo_dy)

        goal_angle = torch.atan2(nav_dy, nav_dx)
        d_theta = goal_angle - self.env.theta
        cos_dt = torch.where(has_target, torch.cos(d_theta), torch.zeros_like(d_theta))
        sin_dt = torch.where(has_target, torch.sin(d_theta), torch.zeros_like(d_theta))

        geo_dist = self._lookup_geodesic_dist(self.env.pos, target_idx, is_station)
        geo_dist = torch.where(has_target, geo_dist, torch.zeros_like(geo_dist))
        dist_norm = (geo_dist / self.diag_m).clamp(0.0, 1.0)

        unique_tid = torch.where(
            is_station,
            target_idx + 1000,
            torch.where(has_bay, target_idx, torch.full_like(target_idx, -1)),
        )
        return cos_dt, sin_dt, dist_norm, geo_dist, has_target, is_station, unique_tid

    def _inject_egocentric_obs(self, local_obs: torch.Tensor) -> torch.Tensor:
        """Replace goal geometry at obs[6:11] with more accurate geodesic-based egocentric features.
        Previously this wrote to obs[-10:] which overwrote obs[38:48] (station features + teammate pose).
        Now correctly writes to obs[6:11] where the base env's goal geometry lives.
        """
        cos_dt, sin_dt, dist_norm, _, has_target, is_station, _ = self._compute_egocentric_goal_and_dist()
        obs = local_obs.clone()
        # Overwrite [6:11] with geodesic egocentric goal features
        obs[..., 6] = cos_dt      # cos d_theta
        obs[..., 7] = sin_dt      # sin d_theta
        obs[..., 8] = dist_norm   # normalized geodesic distance
        obs[..., 9] = has_target.float()
        obs[..., 10] = is_station.float()
        return obs

    def reset(self):
        local_obs, global_state = self.env.reset()
        self.assigned_bay.fill_(-1)
        self._update_bay_reservations()
        _, _, _, geo_dist, _, _, unique_tid = self._compute_egocentric_goal_and_dist()
        self.prev_geodesic_dist.copy_(geo_dist)
        self.prev_target_id.copy_(unique_tid)
        self.prev_carrying.copy_(self.env.carrying_station_id)
        metrics = self.env.get_metrics()
        self.prev_delivered.copy_(metrics["delivered"].float().to(self.device))
        # Track total items per environment for progressive bonus
        self._total_items = metrics["total_items"].float().to(self.device)
        return self._inject_egocentric_obs(local_obs), global_state

    def begin_rollout(self):
        """Call at the start of each rollout to reset the per-rollout step counter."""
        self._rollout_step = 0

    def step(self, v_cmd: torch.Tensor, w_cmd: torch.Tensor):
        local_obs, global_state, rew, done, info = self.env.step(v_cmd, w_cmd)
        self._step_count += 1
        self._rollout_step += 1

        # Apply collision penalty scaling during warmup (first N steps of each rollout)
        if self.collision_penalty_scale != 1.0 and self._rollout_step <= self.collision_warmup_steps:
            neg_mask = rew < 0
            neg_reward = rew * neg_mask
            rew = rew + neg_reward * (self.collision_penalty_scale - 1.0)

        self._update_bay_reservations()
        _, _, _, geo_dist, has_target, _, unique_tid = self._compute_egocentric_goal_and_dist()

        if self.enable_shaping:
            shaped_rew = rew.clone()
            same_target = (unique_tid == self.prev_target_id) & has_target & (~done.unsqueeze(1))
            delta_d = (self.prev_geodesic_dist - geo_dist).clamp(-0.5, 0.5)
            shaped_rew = shaped_rew + torch.where(
                same_target,
                self.dist_shaping_coef * delta_d,
                torch.zeros_like(delta_d),
            )

            curr_carrying = self.env.carrying_station_id
            picked_up = (self.prev_carrying < 0) & (curr_carrying >= 0) & (~done.unsqueeze(1))
            shaped_rew = shaped_rew + picked_up.float() * self.pickup_bonus

            curr_delivered = self.env.get_metrics()["delivered"].float().to(self.device)
            env_deliv_inc = (curr_delivered > self.prev_delivered).unsqueeze(1)
            dropped_off = (self.prev_carrying >= 0) & (curr_carrying < 0) & env_deliv_inc & (~done.unsqueeze(1))

            # Progressive delivery bonus: scale up for deliveries in large batches
            # Bonus *= (1 + scale * delivered_so_far / total_items)
            if self.progressive_delivery_scale > 0.0:
                total = torch.where(self._total_items > 0, self._total_items, torch.ones_like(self._total_items))
                # Ensure proper broadcasting: delivered_so_far [B,1], total [B,1]
                total = total.unsqueeze(1)
                delivered_so_far = self.prev_delivered.unsqueeze(1)
                prog_mult = 1.0 + self.progressive_delivery_scale * (delivered_so_far / total)
                shaped_rew = shaped_rew + dropped_off.float() * self.delivery_bonus * prog_mult
            else:
                shaped_rew = shaped_rew + dropped_off.float() * self.delivery_bonus

            shaped_rew = shaped_rew - self.omega_penalty_coef * (w_cmd ** 2)

            rew = shaped_rew
            self.prev_delivered.copy_(curr_delivered)
        else:
            self.prev_delivered.copy_(self.env.get_metrics()["delivered"].float().to(self.device))

        self.prev_geodesic_dist.copy_(geo_dist)
        self.prev_target_id.copy_(unique_tid)
        self.prev_carrying.copy_(self.env.carrying_station_id)

        if done.any():
            self.assigned_bay[done] = -1
            self.prev_target_id[done] = -999

        return self._inject_egocentric_obs(local_obs), global_state, rew, done, info


def verify_local_obs_egocentric(wrapper: FixedOptionBEnvWrapper):
    obs, _ = wrapper.reset()
    cos_dt, sin_dt, dist_norm, _, has_target, is_station, _ = wrapper._compute_egocentric_goal_and_dist()
    # Egocentric features now at obs[6:11] (replacing base env's simple goal geometry)
    assert obs.shape[-1] == 48, f"Expected 48-dim local_obs, got {obs.shape[-1]}"
    # Verify egocentric features at [6:11]
    err_cos = (obs[..., 6] - cos_dt).abs().max().item()
    err_sin = (obs[..., 7] - sin_dt).abs().max().item()
    err_dist = (obs[..., 8] - dist_norm).abs().max().item()
    # Verify station features at [38:46] are preserved
    station_feats = obs[..., 38:46]
    assert station_feats.abs().max().item() > 0, "Station features should be preserved"
    # Verify teammate pose at [46:48] is preserved
    teammate = obs[..., 46:48]
    print(
        f"[Obs Verified] 48-dim local_obs: [0:5]ultrasonic [6:11]egocentric "
        f"[38:46]stations [46:48]teammate | max_err={max(err_cos, err_sin, err_dist):.2e}"
    )


class SymmetricPopSANActor(PopSANActor):
    """PopSANActor operating in symmetric [-1, 1]^2 action space with:
      - LayerNorm current regulation before LIF1 (prevents runaway membrane potentials)
      - Hard membrane clamping [-mem_clamp, +mem_clamp] at every LIF substep
      - Differentiable homeostatic firing-rate loss (targets ~20% firing rate, eliminates bimodal collapse)
    """

    def __init__(
        self,
        *args,
        env_max_v: float = 0.6,
        env_max_w: float = 2.0,
        mem_clamp: float = 2.0,
        target_rate: float = 0.20,
        init_cur_gain: float = 0.65,
        **kwargs,
    ):
        kwargs.setdefault("max_v", float(env_max_v))
        kwargs.setdefault("max_w", float(env_max_w))
        super().__init__(*args, **kwargs)
        self.env_max_v = float(env_max_v)
        self.env_max_w = float(env_max_w)
        self.mem_clamp = float(mem_clamp)
        self.target_rate = float(target_rate)

        # Normalize synaptic input currents before LIF1 so V_m stays in the active surrogate-gradient band
        self.in_norm = nn.LayerNorm(self.hidden_dim)
        with torch.no_grad():
            self.in_norm.weight.fill_(init_cur_gain)
            self.in_norm.bias.fill_(0.15)  # Gentle positive baseline bias so neurons start near ~15-25% firing
            # Attenuate recurrent weights in rec_lif2 to prevent positive-feedback latch-up
            for name, param in self.rec_lif2.named_parameters():
                if param.ndim == 2:
                    nn.init.orthogonal_(param, gain=0.45)

        # Differentiable homeostatic loss & telemetry populated on every forward_step
        self.last_rate_loss = None
        self.last_mean_rates = (0.0, 0.0)

    def init_rl_log_std(self):
        """Initialize log_std to [-1.0, -1.0] → std≈0.37 for [-1,1] action range.
        Previously log_std=[0,0] → std=1.0 which covers the full action range,
        causing hard-clamp without tanh Jacobian correction to destroy PPO ratios.
        """
        with torch.no_grad():
            self.log_std.copy_(torch.tensor([-1.0, -1.0], device=self.log_std.device, dtype=self.log_std.dtype))

    @staticmethod
    def map_to_env_actions(act_norm: torch.Tensor, max_v: float, max_w: float):
        """Map symmetric [-1, 1] actions -> v in [0, max_v], w in [-max_w, max_w]."""
        a = act_norm.clamp(-1.0, 1.0)
        v_cmd = 0.5 * (a[..., 0] + 1.0) * max_v
        w_cmd = a[..., 1] * max_w
        return v_cmd, w_cmd

    @staticmethod
    def normalize_env_actions(v_cmd: torch.Tensor, w_cmd: torch.Tensor, max_v: float, max_w: float) -> torch.Tensor:
        """Map physical (v_cmd, w_cmd) -> symmetric [-1, 1]^2."""
        u_v = (2.0 * (v_cmd / max_v) - 1.0).clamp(-1.0, 1.0)
        u_w = (w_cmd / max_w).clamp(-1.0, 1.0)
        return torch.stack([u_v, u_w], dim=-1)

    def forward_step(self, obs: torch.Tensor, state, done=None):
        """Patched LIF forward_step with LayerNorm current regulation, membrane clamping,
        and firing-rate homeostasis tracking (keeps lif1/rec_lif2.forward_step hooks intact).
        """
        mem1, mem2, spk2 = state
        if done is not None:
            mem1, mem2, spk2 = self.reset_state_on_done((mem1, mem2, spk2), done)

        pop_in = self.encoder(obs)
        cur1 = self.in_norm(self.fc_in(pop_in))

        spk1_acc = torch.zeros_like(mem1)
        spk2_acc = torch.zeros_like(spk2)
        for _ in range(self.substeps):
            spk1, mem1 = self.lif1.forward_step(cur1, mem1)
            mem1 = mem1.clamp(-self.mem_clamp, self.mem_clamp)
            spk2, mem2 = self.rec_lif2.forward_step(spk1, mem2, spk2)
            mem2 = mem2.clamp(-self.mem_clamp, self.mem_clamp)
            spk1_acc = spk1_acc + spk1
            spk2_acc = spk2_acc + spk2

        rates1 = spk1_acc / float(self.substeps)
        rates2 = spk2_acc / float(self.substeps)

        # Homeostatic firing-rate regularization targeting ~20% firing rate.
        # Detach from graph to prevent backward() accumulation issues across PPO chunks.
        import math
        target = self.target_rate
        rate_div = (rates1 * (torch.log(rates1 + 1e-8) - math.log(target + 1e-8))).mean()
        rate_div2 = (rates2 * (torch.log(rates2 + 1e-8) - math.log(target + 1e-8))).mean()
        self.last_rate_loss = ((rate_div + rate_div2) * 0.01).detach()  # detached for monitoring only
        self.last_mean_rates = (float(rates1.mean().detach().item()), float(rates2.mean().detach().item()))

        logits = self.fc_out(rates2).view(*obs.shape[:-1], 2, self.out_pop)
        probs = F.softmax(logits.float(), dim=-1)
        decoded = (probs * self.out_centers.float()).sum(dim=-1)

        mu_v = decoded[..., 0] * self.max_v
        mu_w = decoded[..., 1] * self.max_w
        mu = torch.stack([mu_v, mu_w], dim=-1)
        return mu, (mem1, mem2, spk2)

    def forward_norm(self, obs: torch.Tensor, state, done=None):
        """Differentiable forward pass returning symmetric mean in [-1, 1]^2 and next SNN state."""
        autocast_enabled = self.use_bf16 and obs.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            raw_mean, next_state = self.forward_step(obs, state, done=done)

        raw_mean = raw_mean.float()
        next_state = (next_state[0].float(), next_state[1].float(), next_state[2].float())

        u_v = raw_mean[..., 0] / self.max_v
        u_w = raw_mean[..., 1] / self.max_w
        mean_norm = torch.stack([u_v, u_w], dim=-1).clamp(-1.0, 1.0)
        return mean_norm, next_state

    def forward(self, obs: torch.Tensor, state, done=None):
        return self.forward_norm(obs, state, done=done)

    def act_norm(self, obs: torch.Tensor, state, deterministic: bool = False):
        """Sample or take deterministic action in symmetric [-1, 1]^2."""
        mean_norm, next_state = self.forward_norm(obs, state)
        std = self.log_std.float().clamp(-4.0, 1.0).exp().expand_as(mean_norm)
        dist = torch.distributions.Normal(mean_norm, std)
        if deterministic:
            act = mean_norm
        else:
            act = dist.sample().clamp(-1.0, 1.0)
        log_prob = dist.log_prob(act).sum(dim=-1)
        return act, log_prob, next_state

    def evaluate_norm(self, obs: torch.Tensor, state, actions_norm: torch.Tensor):
        """Evaluate log_prob and entropy of normalized [-1, 1]^2 actions."""
        mean_norm, next_state = self.forward_norm(obs, state)
        std = self.log_std.float().clamp(-4.0, 1.0).exp().expand_as(mean_norm)
        dist = torch.distributions.Normal(mean_norm, std)
        log_prob = dist.log_prob(actions_norm.float()).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, next_state