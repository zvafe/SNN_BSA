"""Tensorized Caspian-style LIF SNN + EONS evolutionary optimizer on CUDA.

Follows Zhu et al. (ICONS 2024) + RULES.md:
- Tensor Core aligned node count (N_NODES = 48, IN_DIM = 16, OUT_DIM = 4)
- bfloat16 LIF integration & batched matmul across entire EONS population P
- 13 Caspian cycles per sim tick (3 propagation + 10 rate-decoding)
- EONS tournament selection, elitism, structural + parameter mutations, random_factor
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .batch_queue import generate_random_batches
from .gpu_env import ScenarioSpec
from .inventory import StorageInventory
from .khepera4 import Khepera4Robot
from .orchestrator import GreedyOrchestrator, RobotTaskState
from .world_map import WorldMap


LEAK_CHOICES = (1.5, 2.0, 4.0, 8.0, 16.0)


@dataclass
class EONSConfig:
    population_size: int = 64
    num_scenarios: int = 4
    num_robots: int = 6
    n_nodes: int = 48  # Multiple of 16 for Tensor Cores (RULES.md 4.1)
    in_dim: int = 16
    out_dim: int = 4
    starting_hidden: int = 12
    starting_edges: int = 40
    caspian_cycles: int = 13
    decode_cycles: int = 10
    crossover_rate: float = 0.5
    mutation_rate: float = 0.9
    add_node_rate: float = 0.55
    add_edge_rate: float = 0.60
    tournament_size_factor: float = 0.10
    tournament_best_net_factor: float = 0.90
    random_factor: float = 0.10
    num_mutations: int = 3
    num_best: int = 4


def _caspian_step_compiled(
    obs_bf16: torch.Tensor,
    w_bf16: torch.Tensor,
    thresh_bf16: torch.Tensor,
    leak_decay_bf16: torch.Tensor,
    node_mask_bf16: torch.Tensor,
    charge: torch.Tensor,
    spikes: torch.Tensor,
    in_dim: int,
    out_start: int,
    caspian_cycles: int,
    decode_start: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run 13 Caspian LIF cycles for all [P, M*R, N_NODES] in bfloat16 (CUDA Graph safe)."""
    out_counts = torch.zeros(
        (obs_bf16.shape[0], obs_bf16.shape[1], 4),
        dtype=torch.bfloat16,
        device=obs_bf16.device,
    )
    in_drive = obs_bf16 * 127.0  # [P, MR, in_dim]
    active_mask = node_mask_bf16 > 0.5
    cur_charge = charge
    cur_spikes = spikes

    for c in range(caspian_cycles):
        syn_in = torch.bmm(cur_spikes, w_bf16)
        cur_charge = cur_charge * leak_decay_bf16 + syn_in
        drive_pad = torch.nn.functional.pad(in_drive, (0, cur_charge.shape[-1] - in_dim))
        cur_charge = torch.clamp(cur_charge + drive_pad, min=0.0)

        fired = (cur_charge >= thresh_bf16) & active_mask
        cur_spikes = fired.to(torch.bfloat16)
        cur_charge = torch.where(fired, 0.0, cur_charge)

        if c >= decode_start:
            out_counts = out_counts + cur_spikes[..., out_start:]

    v_norm = (out_counts[..., 0] - out_counts[..., 1]) * 0.1
    w_diff = out_counts[..., 2] - out_counts[..., 3]
    w_norm = torch.where(w_diff.abs() <= 1.0, 0.0, w_diff * 0.1)
    return v_norm.to(torch.float32), w_norm.to(torch.float32), cur_charge, cur_spikes


@torch.no_grad()
def _nsga2_rank_and_crowding(objectives: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU NSGA-II non-dominated sorting + crowding distance on [P, K] (maximize all)."""
    P, K = objectives.shape
    dev = objectives.device
    # dom[i, j] is True iff i dominates j
    ge = objectives.unsqueeze(1) >= objectives.unsqueeze(0)
    gt = objectives.unsqueeze(1) > objectives.unsqueeze(0)
    dom = ge.all(dim=-1) & gt.any(dim=-1)
    dom_count = dom.sum(dim=0).clone()

    rank = torch.full((P,), P, dtype=torch.int64, device=dev)
    crowding = torch.zeros((P,), dtype=torch.float32, device=dev)
    unassigned = torch.ones((P,), dtype=torch.bool, device=dev)

    cur_rank = 0
    while unassigned.any():
        front = (dom_count == 0) & unassigned
        if not front.any():
            # Fallback if numerical tie prevents progress
            rank[unassigned] = cur_rank
            break
        rank[front] = cur_rank
        unassigned &= ~front
        dom_count = dom_count - dom[front].sum(dim=0)

        f_idx = torch.nonzero(front, as_tuple=False).squeeze(-1)
        nf = f_idx.numel()
        if nf <= 2:
            crowding[f_idx] = 1e6
        else:
            f_obj = objectives[f_idx]  # [nf, K]
            c_dist = torch.zeros((nf,), dtype=torch.float32, device=dev)
            for k in range(K):
                vals, s_ord = torch.sort(f_obj[:, k])
                span = (vals[-1] - vals[0]).clamp(min=1e-6)
                c_dist[s_ord[0]] = 1e6
                c_dist[s_ord[-1]] = 1e6
                if nf > 2:
                    c_dist[s_ord[1:-1]] += (vals[2:] - vals[:-2]) / span
            crowding[f_idx] = c_dist
        cur_rank += 1

    return rank, crowding


class CaspianEONSPopulation:
    """EONS evolutionary optimizer managing P Caspian-style LIF SNNs on CUDA."""

    def __init__(self, cfg: EONSConfig, seed: int = 42, device: str = "cuda"):
        self.cfg = cfg
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)

        P = cfg.population_size
        N = cfg.n_nodes
        self.out_start = N - cfg.out_dim
        self.hidden_start = cfg.in_dim
        self.hidden_end = self.out_start

        # Genome tensors (on GPU for zero-transfer evaluation)
        self.node_mask = torch.zeros((P, N), dtype=torch.bool, device=self.device)
        self.edge_mask = torch.zeros((P, N, N), dtype=torch.bool, device=self.device)
        self.weights = torch.zeros((P, N, N), dtype=torch.float32, device=self.device)
        self.thresholds = torch.full((P, N), 30.0, dtype=torch.float32, device=self.device)
        self.leak_idx = torch.zeros((P, N), dtype=torch.int64, device=self.device)

        # Static runtime buffers [P, M*R, N]
        MR = cfg.num_scenarios * cfg.num_robots
        self.charge = torch.zeros((P, MR, N), dtype=torch.bfloat16, device=self.device)
        self.spikes = torch.zeros((P, MR, N), dtype=torch.bfloat16, device=self.device)
        self.out_counts = torch.zeros((P, MR, cfg.out_dim), dtype=torch.bfloat16, device=self.device)

        # Compiled stepping function with try/except fallback (RULES.md 1.3 & 2.4)
        self._step_fn = _caspian_step_compiled
        self._compiled = False
        try:
            self._step_fn = torch.compile(_caspian_step_compiled, mode="reduce-overhead")
            self._compiled = True
        except Exception:
            self._step_fn = _caspian_step_compiled
            self._compiled = False

        # Initialize population
        for p in range(P):
            self._init_genome(p)

        # Prepared bfloat16 runtime tensors
        self.w_bf16 = torch.zeros((P, N, N), dtype=torch.bfloat16, device=self.device)
        self.thresh_bf16 = torch.zeros((P, 1, N), dtype=torch.bfloat16, device=self.device)
        self.leak_decay_bf16 = torch.zeros((P, 1, N), dtype=torch.bfloat16, device=self.device)
        self.node_mask_bf16 = torch.zeros((P, 1, N), dtype=torch.bfloat16, device=self.device)
        self.sync_runtime_tensors()

    def _init_genome(self, p: int) -> None:
        N = self.cfg.n_nodes
        self.node_mask[p].zero_()
        self.node_mask[p, : self.cfg.in_dim] = True
        self.node_mask[p, self.out_start :] = True
        # Random initial hidden nodes
        hid_choices = self.rng.choice(
            np.arange(self.hidden_start, self.hidden_end),
            size=min(self.cfg.starting_hidden, self.hidden_end - self.hidden_start),
            replace=False,
        )
        self.node_mask[p, hid_choices] = True

        # Random thresholds & leaks
        self.thresholds[p] = torch.tensor(
            self.rng.integers(5, 80, size=N), dtype=torch.float32, device=self.device
        )
        self.leak_idx[p] = torch.tensor(
            self.rng.integers(0, len(LEAK_CHOICES), size=N), dtype=torch.int64, device=self.device
        )

        # Random edges among active nodes, guaranteeing direct input->output connectivity
        self.edge_mask[p].zero_()
        self.weights[p].zero_()
        active = torch.where(self.node_mask[p])[0].cpu().numpy()
        srcs = active[active < self.out_start]
        dsts = active[active >= self.cfg.in_dim]
        outs = np.arange(self.out_start, N)
        n_direct = self.cfg.starting_edges // 2
        n_general = self.cfg.starting_edges - n_direct
        if len(srcs) > 0 and len(dsts) > 0:
            s_dir = self.rng.choice(np.arange(self.cfg.in_dim), size=n_direct)
            d_dir = self.rng.choice(outs, size=n_direct)
            s_gen = self.rng.choice(srcs, size=n_general)
            d_gen = self.rng.choice(dsts, size=n_general)
            s_idx = np.concatenate([s_dir, s_gen])
            d_idx = np.concatenate([d_dir, d_gen])
            w_vals = self.rng.integers(-127, 128, size=self.cfg.starting_edges)
            for s, d, w in zip(s_idx, d_idx, w_vals):
                self.edge_mask[p, s, d] = True
                self.weights[p, s, d] = float(w)

    def sync_runtime_tensors(self) -> None:
        """Convert evolved integer/float32 genome tensors to bfloat16 runtime buffers."""
        # Zero out edges whose endpoints are inactive
        valid_edges = self.edge_mask & self.node_mask.unsqueeze(2) & self.node_mask.unsqueeze(1)
        self.edge_mask.copy_(valid_edges)
        w_eff = torch.where(valid_edges, self.weights, 0.0)
        self.w_bf16.copy_(w_eff.to(torch.bfloat16))
        self.thresh_bf16.copy_(self.thresholds.unsqueeze(1).to(torch.bfloat16))
        self.node_mask_bf16.copy_(self.node_mask.unsqueeze(1).to(torch.bfloat16))

        leak_vals = torch.tensor(LEAK_CHOICES, dtype=torch.float32, device=self.device)
        lk = leak_vals[torch.clamp(self.leak_idx, min=0, max=len(LEAK_CHOICES) - 1)]
        decay = torch.where(lk > 0.0, 1.0 - 1.0 / lk.clamp(min=1.0), 1.0)
        self.leak_decay_bf16.copy_(decay.unsqueeze(1).to(torch.bfloat16))

    def set_num_robots(self, num_robots: int, num_scenarios: Optional[int] = None) -> None:
        """Resize LIF state buffers for curriculum stage transitions while preserving genomes."""
        self.cfg.num_robots = num_robots
        if num_scenarios is not None:
            self.cfg.num_scenarios = num_scenarios
        P = self.cfg.population_size
        N = self.cfg.n_nodes
        MR = self.cfg.num_scenarios * self.cfg.num_robots
        if self.charge.shape[1] != MR:
            self.charge = torch.zeros((P, MR, N), dtype=torch.bfloat16, device=self.device)
            self.spikes = torch.zeros((P, MR, N), dtype=torch.bfloat16, device=self.device)
            self.out_counts = torch.zeros((P, MR, self.cfg.out_dim), dtype=torch.bfloat16, device=self.device)
        self.reset_state()

    def reset_state(self) -> None:
        """Reset LIF membrane charge and spike buffers at episode start."""
        self.charge.zero_()
        self.spikes.zero_()
        self.out_counts.zero_()
        if hasattr(self, "_eval_charge"):
            self._eval_charge.zero_()
            self._eval_spikes.zero_()

    def get_network_complexity(self) -> torch.Tensor:
        """Return #active_nodes + #active_edges per genome [P]."""
        n_nodes = self.node_mask.sum(dim=1).to(torch.float32)
        n_edges = self.edge_mask.sum(dim=(1, 2)).to(torch.float32)
        return n_nodes + n_edges

    @torch.no_grad()
    def act(self, obs: torch.Tensor, max_v: float, max_w: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute [B, R] velocity commands from [B, R, 16] observations."""
        P = self.cfg.population_size
        M = self.cfg.num_scenarios
        R = self.cfg.num_robots
        obs_p = obs.view(P, M * R, self.cfg.in_dim).to(torch.bfloat16)

        if self._compiled:
            torch.compiler.cudagraph_mark_step_begin()
        v_norm, w_norm, new_charge, new_spikes = self._step_fn(
            obs_p,
            self.w_bf16,
            self.thresh_bf16,
            self.leak_decay_bf16,
            self.node_mask_bf16,
            self.charge,
            self.spikes,
            self.cfg.in_dim,
            self.out_start,
            self.cfg.caspian_cycles,
            self.cfg.caspian_cycles - self.cfg.decode_cycles,
        )
        if self._compiled:
            v_norm = v_norm.clone()
            w_norm = w_norm.clone()
        self.charge.copy_(new_charge)
        self.spikes.copy_(new_spikes)

        cmd_v = (v_norm * max_v).view(P * M, R)
        cmd_w = (w_norm * max_w).view(P * M, R)
        return cmd_v, cmd_w

    @torch.no_grad()
    def act_single(self, genome_idx: int, obs_mr: torch.Tensor, max_v: float, max_w: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single genome [M*R, 16] using the exact same bfloat16/LIF path as act()."""
        MR = obs_mr.shape[0]
        N = self.cfg.n_nodes
        if not hasattr(self, "_eval_charge") or self._eval_charge.shape[1] != MR:
            self._eval_charge = torch.zeros((1, MR, N), dtype=torch.bfloat16, device=self.device)
            self._eval_spikes = torch.zeros((1, MR, N), dtype=torch.bfloat16, device=self.device)
        if not hasattr(self, "_eval_step_fn"):
            if self._compiled:
                try:
                    self._eval_step_fn = torch.compile(_caspian_step_compiled, mode="reduce-overhead")
                except Exception:
                    self._eval_step_fn = _caspian_step_compiled
            else:
                self._eval_step_fn = _caspian_step_compiled

        if self._compiled and self._eval_step_fn is not _caspian_step_compiled:
            torch.compiler.cudagraph_mark_step_begin()
        v_norm, w_norm, new_c, new_s = self._eval_step_fn(
            obs_mr.unsqueeze(0).to(torch.bfloat16),
            self.w_bf16[genome_idx : genome_idx + 1],
            self.thresh_bf16[genome_idx : genome_idx + 1],
            self.leak_decay_bf16[genome_idx : genome_idx + 1],
            self.node_mask_bf16[genome_idx : genome_idx + 1],
            self._eval_charge,
            self._eval_spikes,
            self.cfg.in_dim,
            self.out_start,
            self.cfg.caspian_cycles,
            self.cfg.caspian_cycles - self.cfg.decode_cycles,
        )
        if self._compiled and self._eval_step_fn is not _caspian_step_compiled:
            v_norm = v_norm.clone()
            w_norm = w_norm.clone()
        self._eval_charge.copy_(new_c)
        self._eval_spikes.copy_(new_s)
        return v_norm.squeeze(0) * max_v, w_norm.squeeze(0) * max_w

    @torch.no_grad()
    def evolve(self, fitness: torch.Tensor, objectives: Optional[torch.Tensor] = None) -> None:
        """GPU-vectorized EONS evolution with optional NSGA-II Pareto selection on [P, K] objectives."""
        P = self.cfg.population_size
        N = self.cfg.n_nodes
        dev = self.device
        order = torch.argsort(fitness, descending=True)

        n_best = self.cfg.num_best
        n_random = max(1, int(round(P * self.cfg.random_factor)))
        n_breed = P - n_best - n_random
        t_size = max(2, int(round(P * self.cfg.tournament_size_factor)))

        if objectives is not None:
            rank, crowding = _nsga2_rank_and_crowding(objectives)
            # Lexicographic crowded-comparison score: lower Pareto rank wins, higher crowding breaks ties
            sel_score = -rank.to(torch.float32) * 1e4 + torch.clamp(crowding, max=1e3)
        else:
            sel_score = fitness

        # 1. Batched tournament selection on GPU for p1 and p2
        def _batched_tournament(count: int) -> torch.Tensor:
            cands = torch.randint(0, P, (count, t_size), device=dev)
            cand_score = sel_score[cands]
            best_pos = torch.argmax(cand_score, dim=1)
            rand_pos = torch.randint(0, t_size, (count,), device=dev)
            use_best = torch.rand((count,), device=dev) < self.cfg.tournament_best_net_factor
            pick = torch.where(use_best, best_pos, rand_pos)
            return cands[torch.arange(count, device=dev), pick]

        p1_idx = _batched_tournament(n_breed)
        p2_idx = _batched_tournament(n_breed)

        # Assemble parent indices: [elites | bred | random_placeholder]
        elite_idx = order[:n_best]
        breed_node = self.node_mask[p1_idx].clone()
        breed_edge = self.edge_mask[p1_idx].clone()
        breed_w = self.weights[p1_idx].clone()
        breed_th = self.thresholds[p1_idx].clone()
        breed_lk = self.leak_idx[p1_idx].clone()

        # 2. Batched uniform crossover
        do_cross = torch.rand((n_breed, 1), device=dev) < self.cfg.crossover_rate
        mask_n = do_cross & (torch.rand((n_breed, N), device=dev) < 0.5)
        breed_node = torch.where(mask_n, self.node_mask[p2_idx], breed_node)
        breed_th = torch.where(mask_n, self.thresholds[p2_idx], breed_th)
        breed_lk = torch.where(mask_n, self.leak_idx[p2_idx], breed_lk)
        mask_e = mask_n.unsqueeze(2)
        breed_edge = torch.where(mask_e, self.edge_mask[p2_idx], breed_edge)
        breed_w = torch.where(mask_e, self.weights[p2_idx], breed_w)

        # 3. Batched mutations on GPU
        b_arange = torch.arange(n_breed, device=dev)
        do_mut = torch.rand((n_breed,), device=dev) < self.cfg.mutation_rate
        for _ in range(self.cfg.num_mutations):
            op = torch.rand((n_breed,), device=dev)
            # Node toggle (hidden range)
            nid_hid = torch.randint(self.hidden_start, self.hidden_end, (n_breed,), device=dev)
            toggle_node = do_mut & (op < 0.20)
            add_n = torch.rand((n_breed,), device=dev) < self.cfg.add_node_rate
            cur_n = breed_node[b_arange, nid_hid]
            breed_node[b_arange, nid_hid] = torch.where(toggle_node, add_n, cur_n)

            # Edge add/delete (bias 40% toward output neurons so behavior mutates effectively)
            s_idx = torch.randint(0, self.out_start, (n_breed,), device=dev)
            d_rand = torch.randint(self.cfg.in_dim, N, (n_breed,), device=dev)
            d_out = torch.randint(self.out_start, N, (n_breed,), device=dev)
            d_idx = torch.where(torch.rand((n_breed,), device=dev) < 0.40, d_out, d_rand)
            toggle_edge = do_mut & (op >= 0.20) & (op < 0.55)
            add_e = torch.rand((n_breed,), device=dev) < self.cfg.add_edge_rate
            new_w_rand = torch.randint(-127, 128, (n_breed,), device=dev, dtype=torch.float32)
            breed_edge[b_arange, s_idx, d_idx] = torch.where(
                toggle_edge, add_e, breed_edge[b_arange, s_idx, d_idx]
            )
            breed_w[b_arange, s_idx, d_idx] = torch.where(
                toggle_edge & add_e, new_w_rand, breed_w[b_arange, s_idx, d_idx]
            )

            # Weight jitter directly on ~10% of existing active edges
            mut_w = (do_mut & (op >= 0.55) & (op < 0.85)).view(n_breed, 1, 1)
            hit_e = mut_w & breed_edge & (torch.rand((n_breed, N, N), device=dev) < 0.10)
            dw = torch.randint(-30, 31, (n_breed, N, N), device=dev, dtype=torch.float32)
            breed_w = torch.where(hit_e, torch.clamp(breed_w + dw, -127.0, 127.0), breed_w)

            # Threshold & leak mutation
            mut_th = do_mut & (op >= 0.85)
            nid_any = torch.randint(0, N, (n_breed,), device=dev)
            dth = torch.randint(-20, 21, (n_breed,), device=dev, dtype=torch.float32)
            breed_th[b_arange, nid_any] = torch.where(
                mut_th,
                torch.clamp(breed_th[b_arange, nid_any] + dth, 1.0, 127.0),
                breed_th[b_arange, nid_any],
            )
            new_lk = torch.randint(0, len(LEAK_CHOICES), (n_breed,), device=dev)
            breed_lk[b_arange, nid_any] = torch.where(mut_th, new_lk, breed_lk[b_arange, nid_any])

        # Write elites + bred back
        self.node_mask[:n_best] = self.node_mask[elite_idx]
        self.edge_mask[:n_best] = self.edge_mask[elite_idx]
        self.weights[:n_best] = self.weights[elite_idx]
        self.thresholds[:n_best] = self.thresholds[elite_idx]
        self.leak_idx[:n_best] = self.leak_idx[elite_idx]

        self.node_mask[n_best : n_best + n_breed] = breed_node
        self.edge_mask[n_best : n_best + n_breed] = breed_edge
        self.weights[n_best : n_best + n_breed] = breed_w
        self.thresholds[n_best : n_best + n_breed] = breed_th
        self.leak_idx[n_best : n_best + n_breed] = breed_lk

        # 4. Random fresh networks in tail
        for dst in range(n_best + n_breed, P):
            self._init_genome(dst)

        self.sync_runtime_tensors()

    @torch.no_grad()
    def evolve_es_polish(
        self,
        fitness: torch.Tensor,
        top_k: int = 16,
        sigma_w: float = 4.0,
        sigma_th: float = 2.0,
    ) -> None:
        """Hybrid EONS + ES step: freeze topology of top_k elites and apply Gaussian perturbations to active weights/thresholds."""
        P = self.cfg.population_size
        dev = self.device
        order = torch.argsort(fitness, descending=True)

        n_keep = min(self.cfg.num_best, P)
        k = min(top_k, P)
        top_idx = order[:k]
        keep_idx = order[:n_keep]

        # Preserve top n_keep elites unperturbed
        keep_node = self.node_mask[keep_idx].clone()
        keep_edge = self.edge_mask[keep_idx].clone()
        keep_w = self.weights[keep_idx].clone()
        keep_th = self.thresholds[keep_idx].clone()
        keep_lk = self.leak_idx[keep_idx].clone()

        n_rest = P - n_keep
        if n_rest > 0:
            # Sample parents from top_k elites and freeze their topology
            src = top_idx[torch.arange(n_rest, device=dev) % k]
            rest_node = self.node_mask[src].clone()
            rest_edge = self.edge_mask[src].clone()
            rest_lk = self.leak_idx[src].clone()

            dw = torch.randn_like(self.weights[src]) * sigma_w
            rest_w = torch.where(
                rest_edge,
                torch.clamp(self.weights[src] + dw, -127.0, 127.0),
                self.weights[src],
            )
            dth = torch.randn_like(self.thresholds[src]) * sigma_th
            rest_th = torch.where(
                rest_node,
                torch.clamp(self.thresholds[src] + dth, 1.0, 127.0),
                self.thresholds[src],
            )

            self.node_mask[n_keep:] = rest_node
            self.edge_mask[n_keep:] = rest_edge
            self.weights[n_keep:] = rest_w
            self.thresholds[n_keep:] = rest_th
            self.leak_idx[n_keep:] = rest_lk

        self.node_mask[:n_keep] = keep_node
        self.edge_mask[:n_keep] = keep_edge
        self.weights[:n_keep] = keep_w
        self.thresholds[:n_keep] = keep_th
        self.leak_idx[:n_keep] = keep_lk

        self.sync_runtime_tensors()


def run_greedy_baselines(
    scenarios: List[ScenarioSpec],
    num_robots: int = 6,
    dt: float = 0.05,
    max_time: float = 120.0,
    us_max_range: float = 0.45,
) -> Tuple[List[dict], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run GreedyOrchestrator on the exact ScenarioSpec suite for baseline comparison."""
    world_map = WorldMap()
    inventory = StorageInventory()
    dock_ids = sorted(world_map.get_charging_docks().keys())
    delivery_stations = sorted(world_map.get_delivery_stations().keys())

    results: List[dict] = []
    mk_list, fl_list, ds_list = [], [], []

    for sc in scenarios:
        rng = np.random.default_rng(sc.seed)
        bq = generate_random_batches(
            valid_items=inventory.valid_items,
            valid_delivery_points=delivery_stations,
            num_batches=sc.num_batches,
            min_items_per_batch=sc.min_items,
            max_items_per_batch=sc.max_items,
            rng=rng,
        )
        orch = GreedyOrchestrator(world_map=world_map, inventory=inventory, batch_queue=bq)
        robots: Dict[str, Khepera4Robot] = {}
        for r in range(num_robots):
            dx, dy = world_map.get_node_pos(dock_ids[r])
            rid = f"khepera_{r}"
            robots[rid] = Khepera4Robot(robot_id=rid, x=dx, y=dy, theta=math.pi, us_max_range=us_max_range)
            orch.register_robot_on_dock(rid, dock_ids[r])

        # Track per-item activation & delivery time
        item_act: Dict[str, float] = {it.item_uid: 0.0 for b in bq.batches for it in b.items}
        item_prio: Dict[str, float] = {
            it.item_uid: float(max(1, 10 - b.queue_order)) for b in bq.batches for it in b.items
        }
        item_deliv: Dict[str, float] = {}

        t = 0.0
        injected = False
        shuffled = False
        trajectories: Dict[str, List[Tuple[float, float, float]]] = {rid: [] for rid in robots}

        while t < max_time:
            if sc.inject_time is not None and (not injected) and t >= sc.inject_time and sc.inject_items:
                new_b = bq.add_batch(batch_id=999, items_spec=sc.inject_items, queue_order=0)
                for it in new_b.items:
                    item_act[it.item_uid] = t
                    item_prio[it.item_uid] = 12.0
                injected = True

            if sc.shuffle_time is not None and (not shuffled) and t >= sc.shuffle_time:
                for b in bq.batches:
                    for it in b.items:
                        if it.status == "PENDING":
                            item_prio[it.item_uid] = 15.0 - item_prio[it.item_uid]
                bq.batches.reverse()
                shuffled = True

            orch.update(robots, dt=dt, sim_time=t)
            t += dt

            for rid, rob in robots.items():
                trajectories[rid].append((rob.x, rob.y, rob.theta))
            for b in bq.batches:
                for it in b.items:
                    if it.status == "COMPLETED" and it.item_uid not in item_deliv:
                        item_deliv[it.item_uid] = t

            if bq.is_all_completed and all(
                a.state in (RobotTaskState.DOCKED, RobotTaskState.IDLE) for a in orch.assignments.values()
            ):
                break

        w_sum = sum(item_prio.values()) or 1.0
        weighted_flow = sum(
            item_prio[uid] * max(0.1, item_deliv.get(uid, max_time) - item_act[uid])
            for uid in item_act
        ) / w_sum
        tot_dist = sum(r.total_distance for r in robots.values())
        tot_col = sum(r.collision_count for r in robots.values())

        results.append(
            {
                "scenario": sc.name,
                "makespan_s": round(t, 2),
                "weighted_flow_s": round(weighted_flow, 2),
                "total_distance_m": round(tot_dist, 2),
                "collisions": tot_col,
                "delivered": len(item_deliv),
                "total_items": len(item_act),
                "trajectories": trajectories,
            }
        )
        mk_list.append(t)
        fl_list.append(weighted_flow)
        ds_list.append(tot_dist)

    return (
        results,
        torch.tensor(mk_list, dtype=torch.float32, device="cuda"),
        torch.tensor(fl_list, dtype=torch.float32, device="cuda"),
        torch.tensor(ds_list, dtype=torch.float32, device="cuda"),
    )
