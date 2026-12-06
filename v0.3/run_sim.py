#!/usr/bin/env python3
"""CLI runner for the 2D Khepera 4 greedy orchestration simulation."""

from __future__ import annotations

import argparse

from sim import WarehouseSimulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 2D Khepera 4 Greedy Orchestration Sim")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--docked", type=int, default=4, help="Robots spawned on charging docks")
    parser.add_argument("--random", type=int, default=2, help="Robots spawned randomly on map")
    parser.add_argument("--max-time", type=float, default=180.0, help="Max simulation time (s)")
    parser.add_argument("--dt", type=float, default=0.05, help="Simulation step (s)")
    parser.add_argument("--gui", action="store_true", help="Launch lightweight 2D live viewer window")
    parser.add_argument("--save-plot", type=str, default="", help="Optional path to save final frame PNG")
    args = parser.parse_args()

    sim = WarehouseSimulation(
        num_docked_robots=args.docked,
        num_random_robots=args.random,
        seed=args.seed,
    )

    if args.gui:
        from sim.viewer import SimulationViewer

        SimulationViewer(sim=sim, seed=args.seed).run()
        return

    print(sim.batch_queue.to_markdown_table())
    print("\nInitial robot states:")
    for rid, a in sim.orchestrator.assignments.items():
        r = sim.robots[rid]
        print(f"  {rid}: state={a.state.value}, pos=({r.x:.2f}, {r.y:.2f}), dock={a.dock_id}")

    metrics = sim.run(max_time=args.max_time, dt=args.dt)
    print("\nSimulation metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    if args.save_plot:
        import matplotlib
        matplotlib.use("Agg")
        from sim.visualize import render_frame

        fig = render_frame(sim)
        fig.savefig(args.save_plot, dpi=150, bbox_inches="tight")
        print(f"\nSaved plot to {args.save_plot}")


if __name__ == "__main__":
    main()
