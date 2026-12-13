#!/usr/bin/env python3
"""Reproducible SCSS UPB AC paper experiment runner for v0.5 CT-SGNN.

Executes all 6 scientific data pillars on the widened 12.6m x 5.0m JTI layout
with 20% smaller robots (r=0.16m) and strictly disjoint seed splits:
  - BC teacher demos:  seeds 1000..1199 (200 shifts)
  - PPO rollouts:      seeds 5000+ (unique per training seed & update)
  - Validation gating: seeds 8001..8020 (20 shifts, strictly disjoint from test)
  - Held-out test:     seeds 9001..9050 (50 unseen shifts)
  - OOD stress/scale:  seeds 9101..9120 (20 unseen shifts)

Usage:
  # Fast smoke test (~1-2 min) to verify pipeline end-to-end:
  python run_paper_experiments.py --quick

  # Full publication run (5 training seeds + 4 ablations + 50 test seeds):
  python run_paper_experiments.py --run-id scss_final --update-default-weights
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

V05_DIR = Path(__file__).resolve().parent
if str(V05_DIR) not in sys.path:
    sys.path.insert(0, str(V05_DIR))

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_inspector import LIF_MODULE_NAMES, SGNNProbe
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    NonSpikingCriticNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
    build_hetero_graph,
    decode_assignments,
)
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator
from sim.world_map import WorldMap

# Horowitz (2014) 45nm energy constants (picojoules)
PJ_PER_AC = 0.9
PJ_PER_MAC = 4.6


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Episode Evaluation with Full Scientific Telemetry
# ---------------------------------------------------------------------------
def run_episode_detailed(
    world_map: WorldMap,
    orchestrator: Any,
    seed: int,
    num_robots: int = 6,
    max_time: float = 450.0,
    num_batches: int = 5,
    base_wave2_window: float = 22.0,
    jti_shift: bool = True,
    track_rates: bool = False,
    measure_teacher_agreement: bool = False,
    teacher_ref: Optional[HungarianTeacherOrchestrator] = None,
    record_trajectory: bool = False,
) -> Tuple[Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    """Run one event-driven JTI shift and return comprehensive episode metrics."""
    sim = DotWarehouseSim(
        world_map=world_map,
        num_robots=num_robots,
        max_time=max_time,
        coarseness=0.0,
    )
    sim.reset(
        seed=seed,
        jti_shift=jti_shift,
        num_batches=num_batches,
        base_wave2_window=base_wave2_window,
    )
    if hasattr(orchestrator, "reset"):
        orchestrator.reset()

    rates: List[float] = []
    decision_epochs = 0
    agree_hits = 0
    agree_total = 0
    traj_samples: Optional[List[Dict[str, Any]]] = [] if record_trajectory else None

    if record_trajectory:
        orig_update = sim._update_waves_and_starvation
        next_t = 0.0

        def _wrapped_update(dt: float) -> Dict[str, Any]:
            nonlocal next_t
            res = orig_update(dt)
            if sim.sim_time + 1e-9 >= next_t and traj_samples is not None:
                sts = sim.interpreter.get_states()
                traj_samples.append({
                    "t": round(float(sim.sim_time), 2),
                    "xy": {str(r): [round(float(s.x), 3), round(float(s.y), 3)] for r, s in sts.items()},
                })
                next_t += 0.5
            return res

        sim._update_waves_and_starvation = _wrapped_update  # type: ignore[method-assign]

    dt_k = 0.1
    try:
        while sim.sim_time < sim.max_time and not sim.batch_queue.is_all_completed:
            # Optional teacher top-1 agreement measurement before orchestrator mutates sim
            t_assigns: Dict[int, str] = {}
            if measure_teacher_agreement and teacher_ref is not None:
                raw_t = teacher_ref.compute_assignment(sim)
                t_assigns = {rid: item.item_uid for rid, (item, _bay) in raw_t.items()}

            assigned_before = dict(sim.robot_assigned_uid)
            orchestrator.step_orchestrate(sim, dt_k=dt_k)
            decision_epochs += 1

            if t_assigns:
                for rid, t_uid in t_assigns.items():
                    if assigned_before.get(rid) is None:
                        agree_total += 1
                        if sim.robot_assigned_uid.get(rid) == t_uid:
                            agree_hits += 1

            if track_rates and hasattr(orchestrator, "last_mean_rate"):
                rates.append(float(orchestrator.last_mean_rate))

            elapsed, events, _ = sim.step_until_event(dt=0.1, max_wait_s=60.0)
            dt_k = elapsed
            if any(e.event_type == "EPISODE_DONE" for e in events):
                break
    finally:
        if record_trajectory:
            sim._update_waves_and_starvation = orig_update  # type: ignore[method-assign]

    m = sim.get_metrics()
    # Late wave fractions
    w1_late = 0
    w2_late = 0
    w2_released_cnt = 0
    n_batches = max(1, len(sim.batch_queue.batches))
    for b in sim.batch_queue.batches:
        w1_done_t = max((it.completed_time or sim.sim_time) for it in b.wave1_items) if b.wave1_items else 0.0
        if b.wave1_deadline is not None and (not b.wave1_completed or w1_done_t > b.wave1_deadline):
            w1_late += 1
        if b.wave2_released:
            w2_released_cnt += 1
            w2_done_t = max((it.completed_time or sim.sim_time) for it in b.wave2_items) if b.wave2_items else 0.0
            w2_all_done = all(it.status == "COMPLETED" for it in b.wave2_items)
            if b.wave2_deadline is not None and (not w2_all_done or w2_done_t > b.wave2_deadline):
                w2_late += 1
        else:
            w2_late += 1

    shift_ms = m.makespan if m.makespan is not None else m.sim_time
    avg_batch_ms = m.avg_batch_makespan if m.avg_batch_makespan is not None else m.sim_time
    throughput_bpm = (m.delivered / max(m.sim_time, 1e-3)) * 60.0
    deadhead_ratio = m.deadhead_distance / max(m.total_fleet_distance, 1e-6)

    row: Dict[str, Any] = {
        "seed": seed,
        "delivery_rate": m.delivery_rate,
        "all_delivered": int(sim.batch_queue.is_all_completed),
        "delivered_items": m.delivered,
        "total_items": m.total_items,
        "total_starv_s": m.cp1_starvation_s + m.cp2_starvation_s,
        "cp1_starv_s": m.cp1_starvation_s,
        "cp2_starv_s": m.cp2_starvation_s,
        "late_wave1_frac": w1_late / n_batches,
        "late_wave2_frac": w2_late / n_batches,
        "shift_makespan_s": shift_ms,
        "avg_batch_makespan_s": avg_batch_ms,
        "throughput_bpm": throughput_bpm,
        "total_fleet_dist_m": m.total_fleet_distance,
        "deadhead_dist_m": m.deadhead_distance,
        "deadhead_ratio": deadhead_ratio,
        "dc_wait_s": m.dc_wait_time,
        "max_dc_occ": m.max_dc_occupancy,
        "mid_corridor_traversals": m.mid_corridor_traversals,
        "contact_events": m.contact_events,
        "contact_steps": m.collisions,
        "near_miss_steps": m.near_misses,
        "wall_blocked_steps": m.wall_blocked_steps,
        "charge_trips": m.charge_trips,
        "total_charge_time_s": m.total_charge_time,
        "min_soc": m.min_soc,
        "decision_epochs": decision_epochs,
        "teacher_top1_agreement": (agree_hits / agree_total) if agree_total > 0 else float("nan"),
        "mean_spike_rate": float(np.mean(rates)) if rates else float("nan"),
    }
    return row, traj_samples


# ---------------------------------------------------------------------------
# Stage 1 (BC) & Stage 2 (Semi-MDP PPO) Training — Exact v0.5 Recipe
# ---------------------------------------------------------------------------
def collect_teacher_trajectories(
    world_map: WorldMap,
    num_episodes: int = 200,
    start_seed: int = 1000,
) -> List[List[Dict[str, Any]]]:
    """Collect Hungarian teacher demonstrations (stored on CPU to conserve VRAM)."""
    teacher = HungarianTeacherOrchestrator()
    cpu = torch.device("cpu")
    trajectories: List[List[Dict[str, Any]]] = []
    t0 = time.perf_counter()
    for ep in range(num_episodes):
        sim = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=450.0)
        sim.reset(seed=start_seed + ep, jti_shift=True, num_batches=5)
        ep_steps: List[Dict[str, Any]] = []
        dt_k = 0.1
        while sim.sim_time < sim.max_time and not sim.batch_queue.is_all_completed:
            assigns = teacher.compute_assignment(sim)
            if assigns:
                data, meta = build_hetero_graph(sim, dt_k=dt_k, device=cpu)
                uid_to_tidx = {it.item_uid: idx for idx, it in enumerate(meta.candidate_items)}
                rid_to_ridx = {rid: idx for idx, rid in enumerate(meta.robot_ids)}
                targets: Dict[int, int] = {}
                for rid, (item, _bay_id) in assigns.items():
                    if rid in rid_to_ridx and item.item_uid in uid_to_tidx:
                        targets[rid_to_ridx[rid]] = uid_to_tidx[item.item_uid]
                if targets:
                    ep_steps.append({
                        "data": data,
                        "avail_mask": meta.avail_mask.clone(),
                        "targets": targets,
                        "dt_k": dt_k,
                    })
                for rid, (item, bay_id) in assigns.items():
                    sim.assign_task(rid, item.item_uid, bay_id, item.at_location)
            elapsed, events, _ = sim.step_until_event(dt=0.1, max_wait_s=60.0)
            dt_k = elapsed
            if any(e.event_type == "EPISODE_DONE" for e in events):
                break
        if ep_steps:
            trajectories.append(ep_steps)
    total_steps = sum(len(ep) for ep in trajectories)
    print(f"[BC Data] Collected {len(trajectories)} episodes / {total_steps} decision steps in {time.perf_counter() - t0:.1f}s")
    return trajectories


def train_bc(
    model: nn.Module,
    trajectories: List[List[Dict[str, Any]]],
    world_map: WorldMap,
    val_seeds: Sequence[int],
    device: torch.device,
    save_path: Path,
    *,
    is_snn: bool,
    epochs: int = 6,
    chunk_len: int = 16,
    lr: float = 5e-4,
    lambda_homeo: float = 2.0,
    train_seed: int = 42,
    variant_name: str = "ct_sgnn",
) -> Tuple[List[Dict[str, Any]], float]:
    """Stage 1: Truncated-BPTT Behavior Cloning with validation checkpointing."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = random.Random(train_seed)
    logs: List[Dict[str, Any]] = []
    best_val_starv = float("inf")
    best_val_deliv = -1.0

    for ep_idx in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = list(range(len(trajectories)))
        rng.shuffle(order)

        ce_acc = 0.0
        homeo_acc = 0.0
        rate_acc = 0.0
        correct_pairs = 0
        total_pairs = 0
        step_cnt = 0

        for traj_i in order:
            ep_steps = trajectories[traj_i]
            model.reset_membrane()
            chunk_loss = torch.tensor(0.0, device=device)
            chunk_n = 0

            for st in ep_steps:
                data_dev = st["data"].to(device)
                avail_mask = st["avail_mask"].to(device)
                logits, homeo_loss, mean_rate = model(data_dev, dt_k=st["dt_k"])
                n_t = avail_mask.size(0)

                pair_losses = []
                for r_idx, t_target in st["targets"].items():
                    row = logits[r_idx].clone()
                    mask = avail_mask.clone()
                    mask[t_target] = True
                    row[:n_t] = torch.where(mask, row[:n_t], torch.full_like(row[:n_t], -1e9))
                    row[n_t] = -1e9
                    pair_losses.append(F.cross_entropy(row.unsqueeze(0), torch.tensor([t_target], device=device)))
                    pred = int(torch.argmax(row[:n_t]).item())
                    correct_pairs += int(pred == t_target)
                    total_pairs += 1

                if not pair_losses:
                    continue
                ce = torch.stack(pair_losses).mean()
                step_loss = ce + (lambda_homeo * homeo_loss if is_snn else 0.0)
                chunk_loss = chunk_loss + step_loss
                chunk_n += 1

                ce_acc += float(ce.item())
                homeo_acc += float(homeo_loss.item())
                rate_acc += float(mean_rate.item())
                step_cnt += 1

                if chunk_n >= chunk_len:
                    optimizer.zero_grad()
                    (chunk_loss / chunk_n).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    model.detach_membrane()
                    chunk_loss = torch.tensor(0.0, device=device)
                    chunk_n = 0

            if chunk_n > 0:
                optimizer.zero_grad()
                (chunk_loss / chunk_n).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                model.detach_membrane()

        # Disjoint validation evaluation
        model.eval()
        pol = SGNNOrchestratorPolicy(model, device=device, deterministic=True)
        val_rows = [run_episode_detailed(world_map, pol, s, track_rates=is_snn)[0] for s in val_seeds]
        val_deliv = float(np.mean([r["delivery_rate"] for r in val_rows]))
        val_starv = float(np.mean([r["total_starv_s"] for r in val_rows]))
        val_cp2 = float(np.mean([r["cp2_starv_s"] for r in val_rows]))
        val_ms = float(np.mean([r["shift_makespan_s"] for r in val_rows]))

        accepted = False
        if (val_deliv > best_val_deliv + 1e-6) or (
            abs(val_deliv - best_val_deliv) <= 1e-6 and val_starv < best_val_starv
        ):
            best_val_deliv = val_deliv
            best_val_starv = val_starv
            save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), save_path)
            accepted = True

        wall_s = time.perf_counter() - t0
        log_row = {
            "variant": variant_name,
            "train_seed": train_seed,
            "stage": "BC",
            "step": ep_idx,
            "loss": ce_acc / max(1, step_cnt),
            "homeo_loss": homeo_acc / max(1, step_cnt),
            "mean_spike_rate": rate_acc / max(1, step_cnt) if is_snn else float("nan"),
            "train_top1_acc": correct_pairs / max(1, total_pairs),
            "ep_return": float("nan"),
            "value_loss": float("nan"),
            "critic_explained_var": float("nan"),
            "approx_kl": float("nan"),
            "clip_fraction": float("nan"),
            "early_stop": 0,
            "val_delivery_rate": val_deliv,
            "val_total_starv_s": val_starv,
            "val_cp2_starv_s": val_cp2,
            "val_makespan_s": val_ms,
            "gate_accepted": int(accepted),
            "wall_time_s": wall_s,
        }
        logs.append(log_row)
        print(
            f"[{variant_name} s={train_seed} BC {ep_idx}/{epochs}] "
            f"ce={log_row['loss']:.4f} acc={log_row['train_top1_acc']*100:.1f}% "
            f"rate={rate_acc/max(1,step_cnt):.3f} | val_deliv={val_deliv*100:.1f}% "
            f"val_starv={val_starv:.1f}s {'[SAVED]' if accepted else ''} ({wall_s:.1f}s)"
        )

    return logs, best_val_starv


def _compute_step_reward(step_metrics: Dict[str, Any]) -> float:
    """Semi-MDP per-epoch reward Eq. (1) in main.tex (no spike penalty in reward)."""
    return (
        20.0 * float(step_metrics["batches_done"])
        + 2.0 * float(step_metrics["boxes_delivered"])
        - 2.0 * float(step_metrics["cp2_starv_dt"])
        - 0.5 * float(step_metrics["cp1_starv_dt"])
        - 0.05 * float(step_metrics["deadhead_m"])
        - 0.2 * float(step_metrics["dc_waits"])
    )


def train_ppo(
    actor: nn.Module,
    bc_path: Path,
    best_path: Path,
    world_map: WorldMap,
    val_seeds: Sequence[int],
    device: torch.device,
    *,
    is_snn: bool,
    updates: int = 8,
    episodes_per_update: int = 6,
    ppo_epochs: int = 3,
    clip_eps: float = 0.2,
    target_kl: float = 0.02,
    gae_lambda: float = 0.95,
    eta_discount: float = 0.015,
    lambda_homeo: float = 2.0,
    actor_lr: float = 1.5e-4,
    critic_lr: float = 3e-4,
    train_seed: int = 42,
    seed_offset_idx: int = 0,
    variant_name: str = "ct_sgnn",
) -> List[Dict[str, Any]]:
    """Stage 2: Validation-gated Semi-MDP PPO with decoupled non-spiking critic."""
    actor.load_state_dict(torch.load(bc_path, map_location=device, weights_only=True))
    shutil.copyfile(bc_path, best_path)

    critic = NonSpikingCriticNet(hidden_dim=64).to(device)
    opt_actor = torch.optim.AdamW(actor.parameters(), lr=actor_lr, weight_decay=1e-4)
    opt_critic = torch.optim.AdamW(critic.parameters(), lr=critic_lr, weight_decay=1e-4)

    # Establish initial validation gate threshold from BC checkpoint
    actor.eval()
    init_pol = SGNNOrchestratorPolicy(actor, device=device, deterministic=True)
    init_val = [run_episode_detailed(world_map, init_pol, s, track_rates=is_snn)[0] for s in val_seeds]
    best_val_deliv = float(np.mean([r["delivery_rate"] for r in init_val]))
    best_val_starv = float(np.mean([r["total_starv_s"] for r in init_val]))

    logs: List[Dict[str, Any]] = []
    cpu = torch.device("cpu")

    for upd in range(1, updates + 1):
        t0 = time.perf_counter()
        actor.eval()
        critic.eval()

        rollouts: List[List[Dict[str, Any]]] = []
        ep_returns: List[float] = []
        base_seed = 5000 + seed_offset_idx * 500 + upd * 20

        for ep_i in range(episodes_per_update):
            sim = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=450.0)
            sim.reset(seed=base_seed + ep_i, jti_shift=True, num_batches=5)
            actor.reset_membrane()
            ep_buf: List[Dict[str, Any]] = []
            ep_ret = 0.0
            dt_k = 0.1

            while sim.sim_time < sim.max_time and not sim.batch_queue.is_all_completed:
                data_cpu, meta = build_hetero_graph(sim, dt_k=dt_k, device=cpu)
                has_work = (
                    len(meta.candidate_items) > 0
                    and bool(meta.avail_mask.any().item())
                    and bool(meta.idle_mask.any().item())
                )
                if has_work:
                    data_dev = data_cpu.to(device)
                    idle_dev = meta.idle_mask.to(device)
                    avail_dev = meta.avail_mask.to(device)
                    with torch.no_grad():
                        logits, _, _ = actor(data_dev, dt_k=dt_k)
                        val = float(critic(data_dev).squeeze().item())
                        chosen, old_lp, _ = decode_assignments(
                            logits, idle_dev, avail_dev, deterministic=False
                        )
                    for r_idx, t_idx in chosen.items():
                        rid = meta.robot_ids[r_idx]
                        item = meta.candidate_items[t_idx]
                        bay_id = meta.candidate_bays[t_idx]
                        sim.assign_task(rid, item.item_uid, bay_id, item.at_location)

                    elapsed, events, step_m = sim.step_until_event(dt=0.1, max_wait_s=60.0)
                    done = bool(step_m["done"]) or any(e.event_type == "EPISODE_DONE" for e in events)
                    rew = _compute_step_reward(step_m)
                    ep_ret += rew
                    if chosen:
                        ep_buf.append({
                            "data": data_cpu,
                            "avail_mask": meta.avail_mask.clone(),
                            "chosen": list(chosen.items()),
                            "old_lp": float(old_lp.item()),
                            "val": val,
                            "rew": rew,
                            "dt_k": dt_k,
                            "elapsed": elapsed,
                            "done": done,
                        })
                    dt_k = elapsed
                    if done:
                        break
                else:
                    elapsed, events, step_m = sim.step_until_event(dt=0.1, max_wait_s=60.0)
                    dt_k = elapsed
                    if bool(step_m["done"]) or any(e.event_type == "EPISODE_DONE" for e in events):
                        break

            # Time-aware GAE
            gae = 0.0
            next_v = 0.0
            for s in reversed(ep_buf):
                gamma_k = math.exp(-eta_discount * s["elapsed"])
                mask = 0.0 if s["done"] else 1.0
                delta = s["rew"] + gamma_k * mask * next_v - s["val"]
                gae = delta + gamma_k * gae_lambda * mask * gae
                s["adv"] = gae
                s["ret"] = gae + s["val"]
                next_v = s["val"]

            if ep_buf:
                rollouts.append(ep_buf)
                ep_returns.append(ep_ret)

        all_adv = torch.tensor([s["adv"] for ep in rollouts for s in ep], dtype=torch.float32)
        all_ret = np.array([s["ret"] for ep in rollouts for s in ep], dtype=np.float64)
        all_val = np.array([s["val"] for ep in rollouts for s in ep], dtype=np.float64)
        var_y = float(np.var(all_ret)) if len(all_ret) > 1 else 0.0
        explained_var = 1.0 - float(np.var(all_ret - all_val)) / max(var_y, 1e-8) if var_y > 1e-8 else 0.0

        adv_mean = all_adv.mean() if all_adv.numel() > 0 else torch.tensor(0.0)
        adv_std = all_adv.std() + 1e-6 if all_adv.numel() > 1 else torch.tensor(1.0)

        # PPO epochs with KL early stopping
        actor.train()
        critic.train()
        kls: List[float] = []
        clips: List[float] = []
        p_losses: List[float] = []
        v_losses: List[float] = []
        rates_upd: List[float] = []
        kl_stopped = False

        for _ in range(ppo_epochs):
            if kl_stopped:
                break
            ep_kls: List[float] = []
            for ep_buf in rollouts:
                actor.reset_membrane()
                for s in ep_buf:
                    data_dev = s["data"].to(device)
                    avail_dev = s["avail_mask"].to(device)
                    logits, homeo_loss, mean_rate = actor(data_dev, dt_k=s["dt_k"])
                    n_t = avail_dev.size(0)
                    taken = (~avail_dev).clone()
                    lp_list = []
                    for r_idx, t_idx in s["chosen"]:
                        row = logits[r_idx].clone()
                        avail_here = ~taken
                        row[:n_t] = torch.where(avail_here, row[:n_t], torch.full_like(row[:n_t], -1e9))
                        row[n_t] = -1e9
                        dist = torch.distributions.Categorical(logits=row)
                        lp_list.append(dist.log_prob(torch.tensor(t_idx, device=device)))
                        taken[t_idx] = True

                    if not lp_list:
                        actor.detach_membrane()
                        continue

                    new_lp = torch.stack(lp_list).sum()
                    old_lp = torch.tensor(s["old_lp"], device=device)
                    log_ratio = torch.clamp(new_lp - old_lp, -5.0, 5.0)
                    ratio = torch.exp(log_ratio)
                    adv = (torch.tensor(s["adv"], device=device) - adv_mean.to(device)) / adv_std.to(device)

                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                    p_loss = -torch.min(surr1, surr2)
                    actor_loss = p_loss + (lambda_homeo * homeo_loss if is_snn else 0.0)

                    opt_actor.zero_grad()
                    actor_loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    opt_actor.step()
                    actor.detach_membrane()

                    val_pred = critic(data_dev).squeeze()
                    v_loss = F.mse_loss(val_pred, torch.tensor(s["ret"], dtype=torch.float32, device=device))
                    opt_critic.zero_grad()
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                    opt_critic.step()

                    kl_val = float((old_lp - new_lp).abs().item())
                    ep_kls.append(kl_val)
                    kls.append(kl_val)
                    clips.append(float((ratio - 1.0).abs().item() > clip_eps))
                    p_losses.append(float(p_loss.item()))
                    v_losses.append(float(v_loss.item()))
                    rates_upd.append(float(mean_rate.item()))

            if ep_kls and float(np.mean(ep_kls)) > target_kl:
                kl_stopped = True

        # Disjoint validation-gated checkpointing
        actor.eval()
        pol = SGNNOrchestratorPolicy(actor, device=device, deterministic=True)
        val_rows = [run_episode_detailed(world_map, pol, s, track_rates=is_snn)[0] for s in val_seeds]
        val_deliv = float(np.mean([r["delivery_rate"] for r in val_rows]))
        val_starv = float(np.mean([r["total_starv_s"] for r in val_rows]))
        val_cp2 = float(np.mean([r["cp2_starv_s"] for r in val_rows]))
        val_ms = float(np.mean([r["shift_makespan_s"] for r in val_rows]))

        accepted = False
        if (val_deliv >= best_val_deliv - 1e-6) and (
            val_deliv > best_val_deliv + 1e-6 or val_starv <= best_val_starv
        ):
            best_val_deliv = val_deliv
            best_val_starv = val_starv
            torch.save(actor.state_dict(), best_path)
            accepted = True

        wall_s = time.perf_counter() - t0
        log_row = {
            "variant": variant_name,
            "train_seed": train_seed,
            "stage": "PPO",
            "step": upd,
            "loss": float(np.mean(p_losses)) if p_losses else float("nan"),
            "homeo_loss": float("nan"),
            "mean_spike_rate": float(np.mean(rates_upd)) if (is_snn and rates_upd) else float("nan"),
            "train_top1_acc": float("nan"),
            "ep_return": float(np.mean(ep_returns)) if ep_returns else float("nan"),
            "value_loss": float(np.mean(v_losses)) if v_losses else float("nan"),
            "critic_explained_var": explained_var,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clip_fraction": float(np.mean(clips)) if clips else 0.0,
            "early_stop": int(kl_stopped),
            "val_delivery_rate": val_deliv,
            "val_total_starv_s": val_starv,
            "val_cp2_starv_s": val_cp2,
            "val_makespan_s": val_ms,
            "gate_accepted": int(accepted),
            "wall_time_s": wall_s,
        }
        logs.append(log_row)
        print(
            f"[{variant_name} s={train_seed} PPO {upd}/{updates}] "
            f"ret={log_row['ep_return']:.1f} kl={log_row['approx_kl']:.4f} "
            f"val_deliv={val_deliv*100:.1f}% val_starv={val_starv:.1f}s "
            f"{'[ACCEPTED]' if accepted else '[REJECTED]'} ({wall_s:.1f}s)"
        )

    return logs


# ---------------------------------------------------------------------------
# Pillar 3: SNN Spiking Neuro-Telemetry via SGNNProbe
# ---------------------------------------------------------------------------
def collect_snn_telemetry(
    world_map: WorldMap,
    model: SGNNOrchestratorNet,
    device: torch.device,
    seeds: Sequence[int],
    variant_name: str,
) -> List[Dict[str, Any]]:
    """Capture per-epoch layer/substep firing rates, dead/saturated neurons, and membrane norms."""
    model.eval()
    pol = SGNNOrchestratorPolicy(model, device=device, deterministic=True)
    probe = SGNNProbe(model=model, maxlen=500)
    rows: List[Dict[str, Any]] = []

    try:
        for seed in seeds:
            sim = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=450.0)
            sim.reset(seed=seed, jti_shift=True, num_batches=5)
            pol.reset()
            probe.reset()
            dt_k = 0.1
            # Track per-neuron cumulative spikes across the full shift for dead/saturated audit
            neuron_spk_sum: Dict[str, torch.Tensor] = {}
            neuron_steps: Dict[str, int] = {}

            while sim.sim_time < sim.max_time and not sim.batch_queue.is_all_completed:
                snap = probe.step_and_capture(pol, sim, dt_k=dt_k)
                if snap is not None:
                    row: Dict[str, Any] = {
                        "variant": variant_name,
                        "seed": seed,
                        "epoch_idx": snap.epoch_idx,
                        "sim_time": snap.sim_time,
                        "dt_k": snap.dt_k,
                        "decay_factor": snap.decay_factor,
                        "mean_rate": snap.mean_rate,
                        "homeo_loss": snap.homeo_loss,
                    }
                    # Per-LIF-module firing rate and per-substep rates
                    sub_rates = [[] for _ in range(model.num_substeps)]
                    for lname in LIF_MODULE_NAMES:
                        spk = snap.spikes.get(lname)
                        if spk is not None and spk.ndim == 3:
                            row[f"rate_{lname}"] = float(spk.mean().item())
                            for s_i in range(min(model.num_substeps, spk.shape[0])):
                                sub_rates[s_i].append(float(spk[s_i].mean().item()))
                            # Accumulate per-hidden-unit firing for dead/saturated audit
                            unit_mean = spk.mean(dim=(0, 1))  # [H]
                            if lname not in neuron_spk_sum:
                                neuron_spk_sum[lname] = unit_mean.clone()
                                neuron_steps[lname] = 1
                            else:
                                neuron_spk_sum[lname] += unit_mean
                                neuron_steps[lname] += 1
                        else:
                            row[f"rate_{lname}"] = float("nan")

                    for s_i in range(model.num_substeps):
                        row[f"rate_sub{s_i + 1}"] = float(np.mean(sub_rates[s_i])) if sub_rates[s_i] else float("nan")

                    # Pre/post persistent membrane L2 norms
                    for mname in ("mem1_robot", "mem2_robot", "mem1_station", "mem2_station"):
                        pre_t = snap.pre_mem.get(mname)
                        post_t = snap.post_mem.get(mname)
                        row[f"pre_norm_{mname}"] = (
                            float((pre_t * snap.decay_factor).norm(dim=-1).mean().item())
                            if pre_t is not None
                            else 0.0
                        )
                        row[f"post_norm_{mname}"] = (
                            float(post_t.norm(dim=-1).mean().item())
                            if post_t is not None
                            else 0.0
                        )

                    rows.append(row)

                elapsed, events, _ = sim.step_until_event(dt=0.1, max_wait_s=60.0)
                dt_k = elapsed
                if any(e.event_type == "EPISODE_DONE" for e in events):
                    break

            # Attach episode-level dead/saturated neuron summary to the last row of this seed
            if rows and neuron_spk_sum:
                all_units = torch.cat([neuron_spk_sum[k] / max(1, neuron_steps[k]) for k in neuron_spk_sum])
                dead_frac = float((all_units < 1e-6).float().mean().item())
                sat_frac = float((all_units > 0.80).float().mean().item())
                for r in reversed(rows):
                    if r["seed"] != seed:
                        break
                    r["ep_dead_neuron_frac"] = dead_frac
                    r["ep_saturated_neuron_frac"] = sat_frac
    finally:
        probe.remove_hooks()

    return rows


# ---------------------------------------------------------------------------
# Pillar 4: Honest Per-Module AC vs. MAC Energy Accounting
# ---------------------------------------------------------------------------
def compute_ops_energy_breakdown(
    world_map: WorldMap,
    sgnn_model: SGNNOrchestratorNet,
    dense_model: DenseGNNOrchestratorNet,
    telemetry_rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute exact per-module MACs vs spike-driven ACs under Horowitz 45nm costs."""
    sim = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=450.0)
    sim.reset(seed=9001, jti_shift=True, num_batches=5)
    data, _ = build_hetero_graph(sim, dt_k=0.5, device=torch.device("cpu"))

    H = sgnn_model.hidden_dim
    T_sub = sgnn_model.num_substeps
    n_r = int(data["robot"].x.size(0))
    n_t = int(data["task"].x.size(0))
    n_s = int(data["station"].x.size(0))
    n_m = int(data["roadmap"].x.size(0))

    # Measured mean firing rates per layer from telemetry (fallback to target 0.15)
    def _avg_rate(keys: Sequence[str]) -> float:
        vals = [
            float(r[k])
            for r in telemetry_rows
            for k in keys
            if k in r and not math.isnan(float(r[k]))
        ]
        return float(np.mean(vals)) if vals else 0.15

    r_l1 = {
        "robot": _avg_rate(["rate_lif1_robot"]),
        "task": _avg_rate(["rate_lif1_task"]),
        "station": _avg_rate(["rate_lif1_station"]),
        "roadmap": _avg_rate(["rate_lif1_roadmap"]),
    }
    r_l2 = {
        "robot": _avg_rate(["rate_lif2_robot"]),
        "task": _avg_rate(["rate_lif2_task"]),
        "station": _avg_rate(["rate_lif2_station"]),
        "roadmap": _avg_rate(["rate_lif2_roadmap"]),
    }
    mean_s_bar = float(np.mean(list(r_l1.values()) + list(r_l2.values())))

    # Edge counts
    e_counts = {et: int(data[et].edge_index.size(1)) for et in data.edge_types}
    n_nodes = {"robot": n_r, "task": n_t, "station": n_s, "roadmap": n_m}

    # 1. Node encoders (identical analog MACs for both models)
    enc_macs = n_r * 8 * H + n_t * 7 * H + n_s * 3 * H + n_m * 3 * H

    # 2. HeteroConv per single pass:
    #    - SAGEConv(H, H) on (src, rel, dst): linear_l (dst nodes * H^2) + linear_r (dst nodes * H^2)
    #      plus neighbor aggregation (|E| * H additions; when inputs are binary spikes, weights * spikes -> ACs!)
    #    - GINEConv(MLP H->H->H, edge_dim=5) on (src, rel, dst):
    #      edge_lin (|E| * 5 * H MACs), MLP linear1 (dst * H^2), MLP linear2 (dst * H^2)
    sage_rels = [
        ("robot", "near", "robot"),
        ("roadmap", "hosts", "robot"),
        ("station", "serves", "task"),
        ("robot", "at", "roadmap"),
        ("roadmap", "adj", "roadmap"),
        ("task", "dest", "station"),
    ]
    gine_rels = [
        ("task", "to_robot", "robot"),
        ("robot", "to_task", "task"),
    ]

    dense_conv_macs = 0.0
    for src, rel, dst in sage_rels:
        dense_conv_macs += 2.0 * n_nodes[dst] * H * H  # root + neigh linear
    for src, rel, dst in gine_rels:
        dense_conv_macs += e_counts[(src, rel, dst)] * 5 * H + 2.0 * n_nodes[dst] * H * H
    # Two layers in Dense-GNN
    dense_conv_total_macs = 2.0 * dense_conv_macs

    # For CT-SGNN across T_sub substeps:
    # - conv1 substep 1 receives analog enc_x -> MACs
    # - conv1 substeps 2..T_sub receive binary s2 -> SAGE ops are spike-weighted ACs;
    #   GINE edge_lin + inner MLP layer 2 remain analog MACs (honest accounting!)
    # - conv2 substeps 1..T_sub receive binary s1 -> SAGE ops are spike-weighted ACs;
    #   GINE edge_lin + inner MLP layer 2 remain analog MACs
    snn_core_acs = 0.0
    snn_core_macs = 0.0

    # conv1 substep 1 (analog input enc_x)
    snn_core_macs += dense_conv_macs
    # conv1 substeps 2..T_sub (binary s2 input)
    for src, rel, dst in sage_rels:
        s_rate = 0.5 * (r_l2[src] + r_l2[dst])
        snn_core_acs += (T_sub - 1) * (2.0 * n_nodes[dst] * H * H * s_rate)
    for src, rel, dst in gine_rels:
        # GINE edge feature projection + 2-layer MLP on summed analog+spike features -> counted honestly as MACs
        snn_core_macs += (T_sub - 1) * (e_counts[(src, rel, dst)] * 5 * H + 2.0 * n_nodes[dst] * H * H)

    # conv2 substeps 1..T_sub (binary s1 input)
    for src, rel, dst in sage_rels:
        s_rate = 0.5 * (r_l1[src] + r_l1[dst])
        snn_core_acs += T_sub * (2.0 * n_nodes[dst] * H * H * s_rate)
    for src, rel, dst in gine_rels:
        snn_core_macs += T_sub * (e_counts[(src, rel, dst)] * 5 * H + 2.0 * n_nodes[dst] * H * H)

    # 3. Pointer MLP: [2H + 5 -> H -> 1] for all n_r * n_t pairs (analog MACs in both models)
    pointer_macs = float(n_r * n_t * ((2 * H + 5) * H + H))

    # Totals & energy (pJ)
    dense_total_macs = enc_macs + dense_conv_total_macs + pointer_macs
    dense_total_pj = dense_total_macs * PJ_PER_MAC

    # Optimistic pure-spiking synaptic upper bound (all conv ops treated as spike-driven ACs)
    optimistic_synops_ratio = mean_s_bar * T_sub
    optimistic_energy_ratio = optimistic_synops_ratio * (PJ_PER_AC / PJ_PER_MAC)

    # Honest SAGE-core energy ratio (spike-driven message passing vs dense SAGE)
    dense_sage_macs = 2.0 * sum(2.0 * n_nodes[dst] * H * H for _, _, dst in sage_rels)
    snn_sage_acs = sum(
        (T_sub - 1) * 2.0 * n_nodes[dst] * H * H * 0.5 * (r_l2[src] + r_l2[dst])
        + T_sub * 2.0 * n_nodes[dst] * H * H * 0.5 * (r_l1[src] + r_l1[dst])
        for src, _, dst in sage_rels
    )
    snn_sage_macs = sum(2.0 * n_nodes[dst] * H * H for _, _, dst in sage_rels)  # substep 1
    sage_energy_ratio = (snn_sage_acs * PJ_PER_AC + snn_sage_macs * PJ_PER_MAC) / max(
        dense_sage_macs * PJ_PER_MAC, 1e-6
    )

    # End-to-end hybrid system energy (honestly counting all analog MACs + spiking ACs)
    snn_e2e_macs = enc_macs + snn_core_macs + pointer_macs
    snn_e2e_acs = snn_core_acs
    snn_e2e_pj = snn_e2e_macs * PJ_PER_MAC + snn_e2e_acs * PJ_PER_AC
    e2e_energy_ratio = snn_e2e_pj / max(dense_total_pj, 1e-6)

    sgnn_params = sum(p.numel() for p in sgnn_model.parameters())
    dense_params = sum(p.numel() for p in dense_model.parameters())
    critic_params = sum(p.numel() for p in NonSpikingCriticNet(hidden_dim=H).parameters())

    return {
        "graph_sample": {"n_robots": n_r, "n_tasks": n_t, "n_stations": n_s, "n_roadmap": n_m},
        "params": {"ct_sgnn": sgnn_params, "dense_gnn": dense_params, "critic": critic_params},
        "measured_firing_rates": {"layer1": r_l1, "layer2": r_l2, "overall_mean": mean_s_bar},
        "dense_gnn_ops": {
            "encoders_macs": enc_macs,
            "conv_macs": dense_conv_total_macs,
            "pointer_macs": pointer_macs,
            "total_macs": dense_total_macs,
            "total_energy_pj": dense_total_pj,
        },
        "ct_sgnn_ops": {
            "encoders_macs": enc_macs,
            "conv_acs": snn_core_acs,
            "conv_analog_macs": snn_core_macs,
            "pointer_macs": pointer_macs,
            "total_acs": snn_e2e_acs,
            "total_macs": snn_e2e_macs,
            "total_energy_pj": snn_e2e_pj,
        },
        "energy_ratios": {
            "optimistic_synaptic_upper_bound_ratio": optimistic_energy_ratio,
            "optimistic_savings_pct": (1.0 - optimistic_energy_ratio) * 100.0,
            "spiking_sage_core_ratio": sage_energy_ratio,
            "spiking_sage_core_savings_pct": (1.0 - sage_energy_ratio) * 100.0,
            "hybrid_end_to_end_ratio": e2e_energy_ratio,
            "hybrid_end_to_end_savings_pct": (1.0 - e2e_energy_ratio) * 100.0,
        },
        "constants_pj": {"ac_45nm": PJ_PER_AC, "mac_45nm": PJ_PER_MAC},
    }


# ---------------------------------------------------------------------------
# Pillar 6b: ONNX Export & Latency Benchmark
# ---------------------------------------------------------------------------
class _SGNNONNXWrapper(nn.Module):
    def __init__(self, net: SGNNOrchestratorNet, edge_index_dict: Dict[Any, torch.Tensor]):
        super().__init__()
        self.net = net
        self.edge_index_dict = edge_index_dict

    def forward(self, x_r, x_t, x_s, x_m, ea_rt, m1_r, m2_r, m1_s, m2_s, dt_k):
        from torch_geometric.data import HeteroData

        d = HeteroData()
        d["robot"].x = x_r
        d["task"].x = x_t
        d["station"].x = x_s
        d["roadmap"].x = x_m
        for k, v in self.edge_index_dict.items():
            d[k].edge_index = v
        d["robot", "to_task", "task"].edge_attr = ea_rt
        d["task", "to_robot", "robot"].edge_attr = ea_rt
        self.net.mem1_robot = m1_r
        self.net.mem2_robot = m2_r
        self.net.mem1_station = m1_s
        self.net.mem2_station = m2_s
        logits, _, mean_rate = self.net(d, dt_k=dt_k)
        return logits, mean_rate, self.net.mem1_robot, self.net.mem2_robot, self.net.mem1_station, self.net.mem2_station


def export_and_benchmark_deployment(
    world_map: WorldMap,
    sgnn_weights_path: Path,
    dense_weights_path: Path,
    onnx_out_path: Path,
    n_runs: int = 300,
) -> Dict[str, Any]:
    """Export CT-SGNN to ONNX (explicit membrane I/O) and benchmark CPU/GPU/ONNX latency."""
    cpu = torch.device("cpu")
    sim_ex = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=450.0)
    sim_ex.reset(seed=9001, jti_shift=True, num_batches=5)
    data_ex, _ = build_hetero_graph(sim_ex, dt_k=0.5, device=cpu)

    sgnn_cpu = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(cpu).eval()
    sgnn_cpu.load_state_dict(torch.load(sgnn_weights_path, map_location=cpu, weights_only=True))
    dense_cpu = DenseGNNOrchestratorNet(hidden_dim=64).to(cpu).eval()
    dense_cpu.load_state_dict(torch.load(dense_weights_path, map_location=cpu, weights_only=True))

    def _time_fn(fn, warmup: int = 20, runs: int = n_runs) -> Dict[str, float]:
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            ts.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(ts, dtype=np.float64)
        return {
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
        }

    torch.set_num_threads(1)
    with torch.no_grad():
        pt_sgnn_cpu = _time_fn(lambda: sgnn_cpu(data_ex, dt_k=0.5))
        pt_dense_cpu = _time_fn(lambda: dense_cpu(data_ex, dt_k=0.5))

    result: Dict[str, Any] = {
        "pytorch_cpu_1t_sgnn": pt_sgnn_cpu,
        "pytorch_cpu_1t_dense": pt_dense_cpu,
    }

    if torch.cuda.is_available():
        gpu = torch.device("cuda")
        sgnn_gpu = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(gpu).eval()
        sgnn_gpu.load_state_dict(torch.load(sgnn_weights_path, map_location=gpu, weights_only=True))
        data_gpu = data_ex.to(gpu)

        def _gpu_step() -> None:
            sgnn_gpu(data_gpu, dt_k=0.5)
            torch.cuda.synchronize()

        with torch.no_grad():
            result["pytorch_gpu_sgnn"] = _time_fn(_gpu_step)

    # Export ONNX & verify parity
    try:
        import onnxruntime as ort

        wrapper = _SGNNONNXWrapper(
            sgnn_cpu, {k: data_ex[k].edge_index for k in data_ex.edge_types}
        ).eval()
        onnx_inputs = (
            data_ex["robot"].x,
            data_ex["task"].x,
            data_ex["station"].x,
            data_ex["roadmap"].x,
            data_ex["robot", "to_task", "task"].edge_attr,
            torch.zeros(6, 64),
            torch.zeros(6, 64),
            torch.zeros(2, 64),
            torch.zeros(2, 64),
            torch.tensor(0.5),
        )
        in_names = ["x_r", "x_t", "x_s", "x_m", "ea_rt", "m1_r_in", "m2_r_in", "m1_s_in", "m2_s_in", "dt_k"]
        out_names = ["assign_logits", "mean_rate", "m1_r_out", "m2_r_out", "m1_s_out", "m2_s_out"]

        onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            wrapper,
            onnx_inputs,
            str(onnx_out_path),
            dynamo=False,
            opset_version=17,
            input_names=in_names,
            output_names=out_names,
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        ort_in_names = [inp.name for inp in sess.get_inputs()]
        feed = {name: val.numpy() for name, val in zip(in_names, onnx_inputs) if name in ort_in_names}

        ort_outs = sess.run(None, feed)
        with torch.no_grad():
            pt_outs = wrapper(*onnx_inputs)

        max_diff = max(float(np.abs(p.numpy() - o).max()) for p, o in zip(pt_outs, ort_outs))
        result["onnx_cpu_1t_sgnn"] = _time_fn(lambda: sess.run(None, feed))
        result["onnx_max_abs_diff"] = max_diff
        result["onnx_file_kb"] = round(onnx_out_path.stat().st_size / 1024.0, 1)
    except Exception as exc:
        result["onnx_error"] = str(exc)

    return result


# ---------------------------------------------------------------------------
# CSV Helpers (Incremental Append for Crash Resilience)
# ---------------------------------------------------------------------------
def _append_csv_rows(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = path.exists() and path.stat().st_size > 0
    fieldnames = list(rows[0].keys())
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Main Orchestration Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run full SCSS UPB AC scientific experiments for v0.5 CT-SGNN")
    parser.add_argument("--run-id", type=str, default=None, help="Output folder under v0.5/results/<run-id>")
    parser.add_argument("--quick", action="store_true", help="Fast smoke run (1 seed, fewer episodes/tests)")
    parser.add_argument("--train-seeds", type=str, default="42,101,202,303,404")
    parser.add_argument("--ablation-seeds", type=str, default="42,101,202")
    parser.add_argument("--bc-episodes", type=int, default=200)
    parser.add_argument("--bc-epochs", type=int, default=6)
    parser.add_argument("--ppo-updates", type=int, default=8)
    parser.add_argument("--val-seeds-count", type=int, default=20)
    parser.add_argument("--test-seeds-count", type=int, default=50)
    parser.add_argument("--ood-seeds-count", type=int, default=20)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--update-default-weights", action="store_true", help="Copy seed-42 best weights into v0.5/weights/")
    args = parser.parse_args()

    if args.quick:
        train_seeds = [42]
        ablation_seeds = [42]
        bc_episodes = 20
        bc_epochs = 2
        ppo_updates = 2
        val_seeds = list(range(8001, 8004))
        test_seeds = list(range(9001, 9006))
        ood_seeds = list(range(9101, 9104))
        telem_seeds = list(range(9001, 9003))
        run_id = args.run_id or f"quick_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        train_seeds = [int(x.strip()) for x in args.train_seeds.split(",") if x.strip()]
        ablation_seeds = [int(x.strip()) for x in args.ablation_seeds.split(",") if x.strip()]
        bc_episodes = args.bc_episodes
        bc_epochs = args.bc_epochs
        ppo_updates = args.ppo_updates
        val_seeds = list(range(8001, 8001 + args.val_seeds_count))
        test_seeds = list(range(9001, 9001 + args.test_seeds_count))
        ood_seeds = list(range(9101, 9101 + args.ood_seeds_count))
        telem_seeds = list(range(9001, 9011))
        run_id = args.run_id or f"scss_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    out_dir = V05_DIR / "results" / run_id
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    world_map = WorldMap()
    teacher_ref = HungarianTeacherOrchestrator()

    config = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "map_size_m": [world_map.width_m, world_map.height_m],
        "robot_radius_m": 0.16,
        "train_seeds": train_seeds,
        "ablation_seeds": ablation_seeds,
        "bc_episodes": bc_episodes,
        "bc_epochs": bc_epochs,
        "ppo_updates": ppo_updates,
        "val_seeds": [val_seeds[0], val_seeds[-1]],
        "test_seeds": [test_seeds[0], test_seeds[-1]],
        "ood_seeds": [ood_seeds[0], ood_seeds[-1]],
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"=== SCSS UPB AC Paper Experiment Suite ({run_id}) ===")
    print(f"Device: {config['gpu_name']} | Map: {world_map.width_m}m x {world_map.height_m}m | r=0.16m")
    print(f"Train seeds: {train_seeds} | Val: {val_seeds[0]}..{val_seeds[-1]} | Test: {test_seeds[0]}..{test_seeds[-1]}")

    raw_csv = out_dir / "raw_episodes.csv"
    train_csv = out_dir / "training_logs.csv"
    telem_csv = out_dir / "snn_telemetry.csv"

    # 1. Collect BC Teacher demonstrations once
    trajectories = collect_teacher_trajectories(world_map, num_episodes=bc_episodes, start_seed=1000)

    # 2. Evaluate Baselines (Greedy & Hungarian Teacher) on nominal + OOD scenarios
    scenarios = [
        ("nominal", dict(num_robots=6, num_batches=5, base_wave2_window=22.0, max_time=450.0), test_seeds),
        ("fleet_4", dict(num_robots=4, num_batches=5, base_wave2_window=22.0, max_time=450.0), ood_seeds),
        ("fleet_8", dict(num_robots=8, num_batches=5, base_wave2_window=22.0, max_time=450.0), ood_seeds),
        ("tight_deadlines", dict(num_robots=6, num_batches=5, base_wave2_window=16.0, max_time=450.0), ood_seeds),
        ("extended_8batches", dict(num_robots=6, num_batches=8, base_wave2_window=22.0, max_time=700.0), ood_seeds),
    ]

    traj_records: Dict[str, Any] = {}
    print("\n--- Evaluating Baselines (Greedy & Teacher) ---")
    for base_name, orch in [("Greedy", GreedyDotOrchestrator()), ("Teacher", HungarianTeacherOrchestrator())]:
        for scen_name, kw, s_list in scenarios:
            rows = []
            for s in s_list:
                rec_traj = (scen_name == "nominal" and s == test_seeds[-1])
                row, traj = run_episode_detailed(
                    world_map,
                    orch,
                    s,
                    measure_teacher_agreement=(base_name == "Greedy" and scen_name == "nominal"),
                    teacher_ref=teacher_ref,
                    record_trajectory=rec_traj,
                    **kw,
                )
                row.update({"policy": base_name, "stage": "baseline", "train_seed": 0, "scenario": scen_name})
                rows.append(row)
                if rec_traj and traj is not None:
                    traj_records[base_name] = {"seed": s, "frames": traj}
            _append_csv_rows(raw_csv, rows)
            print(
                f"  {base_name:<10} [{scen_name:<17}] deliv={np.mean([r['delivery_rate'] for r in rows])*100:5.1f}% "
                f"starv={np.mean([r['total_starv_s'] for r in rows]):6.1f}s "
                f"mid={np.mean([r['mid_corridor_traversals'] for r in rows]):4.1f} "
                f"blocked={np.mean([r['wall_blocked_steps'] for r in rows]):4.1f}"
            )

    # 3. Main Multi-Seed Training & Evaluation: CT-SGNN & Dense-GNN (5 seeds)
    print("\n--- Multi-Seed Training: CT-SGNN & Dense-GNN ---")
    for idx, tseed in enumerate(train_seeds):
        for model_kind in ("CT-SGNN", "Dense-GNN"):
            is_snn = model_kind == "CT-SGNN"
            set_seed(tseed)
            model: nn.Module = (
                SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
                if is_snn
                else DenseGNNOrchestratorNet(hidden_dim=64).to(device)
            )
            bc_path = ckpt_dir / f"{model_kind.lower().replace('-', '_')}_s{tseed}_bc.pt"
            best_path = ckpt_dir / f"{model_kind.lower().replace('-', '_')}_s{tseed}_best.pt"

            bc_logs, _ = train_bc(
                model,
                trajectories,
                world_map,
                val_seeds,
                device,
                bc_path,
                is_snn=is_snn,
                epochs=bc_epochs,
                train_seed=tseed,
                variant_name=model_kind,
            )
            _append_csv_rows(train_csv, bc_logs)

            ppo_logs = train_ppo(
                model,
                bc_path,
                best_path,
                world_map,
                val_seeds,
                device,
                is_snn=is_snn,
                updates=ppo_updates,
                train_seed=tseed,
                seed_offset_idx=idx,
                variant_name=model_kind,
            )
            _append_csv_rows(train_csv, ppo_logs)

            # Evaluate BC checkpoint (nominal only) and BC+PPO best checkpoint (nominal + OOD)
            for stage_lbl, wpath, eval_ood in [("BC", bc_path, False), ("BC+PPO", best_path, True)]:
                model.load_state_dict(torch.load(wpath, map_location=device, weights_only=True))
                model.eval()
                pol = SGNNOrchestratorPolicy(model, device=device, deterministic=True)
                for scen_name, kw, s_list in scenarios:
                    if scen_name != "nominal" and not eval_ood:
                        continue
                    rows = []
                    for s in s_list:
                        rec_traj = (
                            model_kind == "CT-SGNN"
                            and stage_lbl == "BC+PPO"
                            and tseed == train_seeds[0]
                            and scen_name == "nominal"
                            and s == test_seeds[-1]
                        )
                        row, traj = run_episode_detailed(
                            world_map,
                            pol,
                            s,
                            track_rates=is_snn,
                            measure_teacher_agreement=(scen_name == "nominal"),
                            teacher_ref=teacher_ref,
                            record_trajectory=rec_traj,
                            **kw,
                        )
                        row.update({
                            "policy": model_kind,
                            "stage": stage_lbl,
                            "train_seed": tseed,
                            "scenario": scen_name,
                        })
                        rows.append(row)
                        if rec_traj and traj is not None:
                            traj_records["CT-SGNN"] = {"seed": s, "frames": traj}
                    _append_csv_rows(raw_csv, rows)
                    print(
                        f"  EVAL {model_kind:<9} ({stage_lbl:<6}, s={tseed}) [{scen_name:<17}] "
                        f"deliv={np.mean([r['delivery_rate'] for r in rows])*100:5.1f}% "
                        f"starv={np.mean([r['total_starv_s'] for r in rows]):6.1f}s "
                        f"contacts={np.mean([r['contact_events'] for r in rows]):4.1f}"
                    )

    # 4. Controlled Ablations (A1: Persistence, A2: Homeostasis, A3: Substeps T_sub)
    if not args.skip_ablations:
        print("\n--- Controlled Ablations (A1 Persistence, A2 Homeostasis, A3 T_sub) ---")
        ablation_specs = [
            ("CT-SGNN (Reset)", dict(num_substeps=4, persistence_mode="reset"), 2.0),
            ("CT-SGNN (No-Decay)", dict(num_substeps=4, persistence_mode="no_decay"), 2.0),
            ("CT-SGNN (No-Homeo)", dict(num_substeps=4, persistence_mode="ct_decay"), 0.0),
            ("CT-SGNN (T=1)", dict(num_substeps=1, persistence_mode="ct_decay"), 2.0),
            ("CT-SGNN (T=2)", dict(num_substeps=2, persistence_mode="ct_decay"), 2.0),
            ("CT-SGNN (T=8)", dict(num_substeps=8, persistence_mode="ct_decay"), 2.0),
        ]
        for a_idx, (ab_name, model_kw, lam_h) in enumerate(ablation_specs):
            slug = ab_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").replace("=", "")
            for s_idx, tseed in enumerate(ablation_seeds):
                set_seed(tseed)
                ab_model = SGNNOrchestratorNet(hidden_dim=64, **model_kw).to(device)
                bc_p = ckpt_dir / f"{slug}_s{tseed}_bc.pt"
                best_p = ckpt_dir / f"{slug}_s{tseed}_best.pt"
                bc_l, _ = train_bc(
                    ab_model, trajectories, world_map, val_seeds, device, bc_p,
                    is_snn=True, epochs=bc_epochs, lambda_homeo=lam_h,
                    train_seed=tseed, variant_name=ab_name,
                )
                _append_csv_rows(train_csv, bc_l)
                ppo_l = train_ppo(
                    ab_model, bc_p, best_p, world_map, val_seeds, device,
                    is_snn=True, updates=ppo_updates, lambda_homeo=lam_h,
                    train_seed=tseed, seed_offset_idx=10 + a_idx * 5 + s_idx,
                    variant_name=ab_name,
                )
                _append_csv_rows(train_csv, ppo_l)

                ab_model.load_state_dict(torch.load(best_p, map_location=device, weights_only=True))
                ab_model.eval()
                ab_pol = SGNNOrchestratorPolicy(ab_model, device=device, deterministic=True)
                rows = []
                for s in test_seeds:
                    row, _ = run_episode_detailed(
                        world_map, ab_pol, s, track_rates=True,
                        measure_teacher_agreement=True, teacher_ref=teacher_ref,
                    )
                    row.update({"policy": ab_name, "stage": "BC+PPO", "train_seed": tseed, "scenario": "nominal"})
                    rows.append(row)
                _append_csv_rows(raw_csv, rows)
                print(
                    f"  ABLATION {ab_name:<20} (s={tseed}) "
                    f"deliv={np.mean([r['delivery_rate'] for r in rows])*100:5.1f}% "
                    f"starv={np.mean([r['total_starv_s'] for r in rows]):6.1f}s "
                    f"rate={np.mean([r['mean_spike_rate'] for r in rows]):.3f}"
                )

    # 5. Pillar 3 & 4: SNN Spiking Telemetry + Honest Energy Breakdown
    print("\n--- Capturing SNN Neuro-Telemetry & Energy Accounting ---")
    lead_seed = train_seeds[0]
    lead_sgnn_path = ckpt_dir / f"ct_sgnn_s{lead_seed}_best.pt"
    lead_dense_path = ckpt_dir / f"dense_gnn_s{lead_seed}_best.pt"

    lead_sgnn = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
    lead_sgnn.load_state_dict(torch.load(lead_sgnn_path, map_location=device, weights_only=True))
    telem_rows = collect_snn_telemetry(world_map, lead_sgnn, device, telem_seeds, variant_name="CT-SGNN")
    _append_csv_rows(telem_csv, telem_rows)

    no_homeo_path = ckpt_dir / f"ct_sgnn_no_homeo_s{ablation_seeds[0]}_best.pt"
    if no_homeo_path.exists():
        nh_model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
        nh_model.load_state_dict(torch.load(no_homeo_path, map_location=device, weights_only=True))
        nh_telem = collect_snn_telemetry(world_map, nh_model, device, telem_seeds, variant_name="CT-SGNN (No-Homeo)")
        _append_csv_rows(telem_csv, nh_telem)

    lead_dense = DenseGNNOrchestratorNet(hidden_dim=64).to(torch.device("cpu"))
    lead_dense.load_state_dict(torch.load(lead_dense_path, map_location="cpu", weights_only=True))
    ops_breakdown = compute_ops_energy_breakdown(world_map, lead_sgnn.cpu(), lead_dense, telem_rows)
    with open(out_dir / "ops_energy_breakdown.json", "w", encoding="utf-8") as f:
        json.dump(ops_breakdown, f, indent=2)

    # 6. Pillar 6b: ONNX Export & Deployment Latency Benchmark
    print("\n--- Exporting ONNX & Benchmarking Latency ---")
    onnx_path = out_dir / "sgnn_jti_best.onnx"
    lat_bench = export_and_benchmark_deployment(
        world_map, lead_sgnn_path, lead_dense_path, onnx_path, n_runs=100 if args.quick else 400
    )
    with open(out_dir / "latency_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(lat_bench, f, indent=2)

    with open(out_dir / "trajectory_samples.json", "w", encoding="utf-8") as f:
        json.dump(traj_records, f)

    # Optionally update default v0.5/weights/ so test_window_v2.py uses the new widened-map weights
    if args.update_default_weights:
        wdir = V05_DIR / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ckpt_dir / f"ct_sgnn_s{lead_seed}_bc.pt", wdir / "sgnn_jti_bc.pt")
        shutil.copyfile(lead_sgnn_path, wdir / "sgnn_jti_best.pt")
        shutil.copyfile(ckpt_dir / f"dense_gnn_s{lead_seed}_bc.pt", wdir / "dense_jti_bc.pt")
        shutil.copyfile(lead_dense_path, wdir / "dense_jti_best.pt")
        if onnx_path.exists():
            shutil.copyfile(onnx_path, wdir / "sgnn_jti_best.onnx")
        print(f"[Weights] Updated default checkpoints in {wdir}")

    print(f"\n=== Completed! All raw data saved to: {out_dir} ===")
    print(f"Next step: python analyze_paper_results.py --results-dir {out_dir}")


if __name__ == "__main__":
    main()
