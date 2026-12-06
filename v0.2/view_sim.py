#!/usr/bin/env python3
"""Launch the lightweight 2D Tkinter viewer for the Khepera 4 greedy orchestration sim."""

from sim import WarehouseSimulation
from sim.viewer import SimulationViewer


def main() -> None:
    sim = WarehouseSimulation(num_docked_robots=4, num_random_robots=2, seed=42)
    viewer = SimulationViewer(sim=sim, seed=42)
    viewer.run()


if __name__ == "__main__":
    main()
