"""Benchmark v0.4 orchestrators: Greedy vs Hungarian Teacher vs snnTorch SGNN."""

from __future__ import annotations

import argparse
import os
from typing import Callable, List, Tuple

import torch

from sim.dot_sim import DotWarehouseSim, SimMetrics
from sim.sgnn_orchestrator import SGNNOrchestratorNet, SGNNOrchestratorPolicy
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator


def run_episode(
    sim: DotWarehouseSim,
    orchestrate_fn: Callable[[DotWarehouseSim], None],
    seed: int,
    num_batches: int,
    min_items: int,
    max_items: int,
    orchestrate_every: int = 5,
    max_steps: int = 1200,
) -> SimMetrics:
    sim.reset(
        seed=seed,
        num_batches=num_batches,
        min_items_per_batch=min_items,
        max_items_per_batch=max_items,
    )
    for step_idx in range(max_steps):
        if step_idx % orchestrate_every == 0:
            orchestrate_fn(sim)
        info = sim.step(dt=0.1)
        if info.done:
            break
    return sim.get_metrics()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v0.4 orchestrators")
    parser.add_argument("--weights", type=str, default="weights/sgnn_best.pt")
    parser.add_argument("--num-robots", type=int, default=4)
    parser.add_argument("--coarseness", type=float, default=0.3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DotWarehouseSim(
        num_robots=args.num_robots, max_time=120.0, coarseness=args.coarseness
    )

    scenarios: List[Tuple[str, int, int, int, int]] = [
        ("unseen_9001_small", 9001, 2, 2, 3),
        ("unseen_9002_med", 9002, 3, 2, 4),
        ("unseen_9003_large", 9003, 5, 3, 5),
    ]

    greedy = GreedyDotOrchestrator()
    hungarian = HungarianTeacherOrchestrator()

    sgnn_policy = None
    if os.path.exists(args.weights):
        model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4, horizon_steps=3).to(device)
        model.load_state_dict(torch.load(args.weights, map_location=device))
        model.eval()
        sgnn_policy = SGNNOrchestratorPolicy(model=model, device=device, deterministic=True)

    print(f"{'Scenario':<20} | {'Orchestrator':<12} | {'Delivered':<10} | {'Rate':<7} | {'Time':<7} | {'Col'}")
    print("-" * 74)

    for name, seed, nb, lo, hi in scenarios:
        for label, fn in [
            ("Greedy", greedy.step_orchestrate),
            ("Hungarian", hungarian.step_orchestrate),
        ]:
            m = run_episode(sim, fn, seed, nb, lo, hi)
            print(
                f"{name:<20} | {label:<12} | {m.delivered:>3}/{m.total_items:<6} | "
                f"{m.delivery_rate*100:5.1f}% | {m.sim_time:5.1f}s | {m.collisions}"
            )
        if sgnn_policy is not None:
            sgnn_policy.reset()
            m = run_episode(sim, sgnn_policy.step_orchestrate, seed, nb, lo, hi)
            print(
                f"{name:<20} | {'SGNN':<12} | {m.delivered:>3}/{m.total_items:<6} | "
                f"{m.delivery_rate*100:5.1f}% | {m.sim_time:5.1f}s | {m.collisions}"
            )
        print("-" * 74)


if __name__ == "__main__":
    main()
