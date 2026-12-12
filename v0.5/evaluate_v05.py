"""Benchmark v0.5 orchestrators on JTI Pipera 2-Wave shifts.

Compares Greedy, Hungarian Teacher, Dense-GNN ablation, and CT-SGNN using
event-driven stepping (`step_until_event`) and reports mean +/- 95% CI metrics.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import Any, Dict, List

import numpy as np
import torch

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
)
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator
from sim.world_map import WorldMap


def run_episode(
    world_map: WorldMap,
    orchestrator: Any,
    seed: int,
    num_robots: int = 6,
    max_time: float = 450.0,
    num_batches: int = 5,
    jti_shift: bool = True,
    coarseness: float = 0.0,
    track_rates: bool = False,
) -> Dict[str, float]:
    """Run one event-driven shift episode and return scalar metrics."""
    sim = DotWarehouseSim(
        world_map=world_map,
        num_robots=num_robots,
        max_time=max_time,
        coarseness=coarseness,
    )
    sim.reset(seed=seed, jti_shift=jti_shift, num_batches=num_batches)
    if hasattr(orchestrator, "reset"):
        orchestrator.reset()

    rates: List[float] = []
    dt_k = 0.1
    while sim.sim_time < sim.max_time and not sim.batch_queue.is_all_completed:
        orchestrator.step_orchestrate(sim, dt_k=dt_k)
        if track_rates and hasattr(orchestrator, "last_mean_rate"):
            rates.append(float(orchestrator.last_mean_rate))
        elapsed, events, _ = sim.step_until_event(dt=0.1, max_wait_s=60.0)
        dt_k = elapsed
        if any(e.event_type == "EPISODE_DONE" for e in events):
            break

    m = sim.get_metrics()
    return {
        "delivery_rate": m.delivery_rate,
        "total_starv": m.cp1_starvation_s + m.cp2_starvation_s,
        "cp1_starv": m.cp1_starvation_s,
        "cp2_starv": m.cp2_starvation_s,
        "avg_batch_ms": m.avg_batch_makespan if m.avg_batch_makespan is not None else m.sim_time,
        "makespan": m.makespan if m.makespan is not None else m.sim_time,
        "dc_wait": m.dc_wait_time,
        "collisions": float(m.collisions),
        "mean_rate": float(np.mean(rates)) if rates else 0.0,
    }


def summarize_results(res_list: List[Dict[str, float]]) -> Dict[str, tuple[float, float]]:
    """Compute (mean, 95% CI) for each metric across seeds."""
    keys = [
        "delivery_rate",
        "total_starv",
        "cp2_starv",
        "avg_batch_ms",
        "makespan",
        "dc_wait",
        "collisions",
        "mean_rate",
    ]
    out: Dict[str, tuple[float, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in res_list], dtype=np.float64)
        mean = float(vals.mean())
        ci95 = (
            1.96 * float(vals.std(ddof=1)) / math.sqrt(len(vals))
            if len(vals) > 1
            else 0.0
        )
        out[k] = (mean, ci95)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v0.5 JTI 2-wave orchestrators")
    parser.add_argument("--weights", type=str, default="weights/sgnn_jti_best.pt")
    parser.add_argument("--dense-weights", type=str, default="weights/dense_jti_best.pt")
    parser.add_argument("--num-robots", type=int, default=6)
    parser.add_argument("--max-time", type=float, default=450.0)
    parser.add_argument("--num-batches", type=int, default=5)
    parser.add_argument("--coarseness", type=float, default=0.0)
    parser.add_argument("--seed-start", type=int, default=9001)
    parser.add_argument("--num-seeds", type=int, default=30)
    parser.add_argument("--no-jti-shift", action="store_true", help="Disable JTI 2-wave shift generator")
    args = parser.parse_args()

    jti_shift = not args.no_jti_shift
    seeds = list(range(args.seed_start, args.seed_start + args.num_seeds))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    world_map = WorldMap()

    policies: List[tuple[str, Any, bool]] = [
        ("Greedy", GreedyDotOrchestrator(), False),
        ("Teacher", HungarianTeacherOrchestrator(), False),
    ]

    if args.dense_weights and os.path.exists(args.dense_weights):
        dense_model = DenseGNNOrchestratorNet(hidden_dim=64).to(device)
        dense_model.load_state_dict(torch.load(args.dense_weights, map_location=device, weights_only=True))
        dense_model.eval()
        policies.append(
            ("Dense-GNN", SGNNOrchestratorPolicy(model=dense_model, device=device, deterministic=True), False)
        )

    if args.weights and os.path.exists(args.weights):
        sgnn_model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
        sgnn_model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
        sgnn_model.eval()
        policies.append(
            ("CT-SGNN", SGNNOrchestratorPolicy(model=sgnn_model, device=device, deterministic=True), True)
        )
    else:
        print(f"[warn] SGNN weights not found at {args.weights}")

    t0 = time.perf_counter()
    print(
        f"Evaluating {len(policies)} policies on {len(seeds)} seeds "
        f"({seeds[0]}..{seeds[-1]}), robots={args.num_robots}, "
        f"jti_shift={jti_shift}, max_time={args.max_time:.0f}s\n"
    )
    header = (
        f"{'Policy':<11} | {'Deliv%':>7} | {'Total Starv(s)':>15} | "
        f"{'CP2 Starv(s)':>13} | {'Batch MS(s)':>13} | {'Shift MS(s)':>13} | "
        f"{'DC Wait':>10} | {'Contacts':>8} | {'SpikeRate':>9}"
    )
    print(header)
    print("-" * len(header))

    for name, orch, track_rates in policies:
        results = [
            run_episode(
                world_map=world_map,
                orchestrator=orch,
                seed=s,
                num_robots=args.num_robots,
                max_time=args.max_time,
                num_batches=args.num_batches,
                jti_shift=jti_shift,
                coarseness=args.coarseness,
                track_rates=track_rates,
            )
            for s in seeds
        ]
        s = summarize_results(results)
        rate_str = f"{s['mean_rate'][0]:.4f}" if track_rates else "   -   "
        print(
            f"{name:<11} | {s['delivery_rate'][0] * 100:6.1f}% | "
            f"{s['total_starv'][0]:6.2f}±{s['total_starv'][1]:6.2f} | "
            f"{s['cp2_starv'][0]:5.2f}±{s['cp2_starv'][1]:5.2f} | "
            f"{s['avg_batch_ms'][0]:5.2f}±{s['avg_batch_ms'][1]:5.2f} | "
            f"{s['makespan'][0]:5.2f}±{s['makespan'][1]:5.2f} | "
            f"{s['dc_wait'][0]:4.2f}±{s['dc_wait'][1]:4.2f} | "
            f"{s['collisions'][0]:8.1f} | {rate_str:>9}"
        )

    print(f"\nCompleted in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()

