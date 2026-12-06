"""2D Matplotlib visualizer for the Khepera 4 factory simulation."""

from __future__ import annotations

import math
from typing import Optional

import matplotlib.patches as patches
import matplotlib.pyplot as plt

from .orchestrator import RobotTaskState
from .simulation import WarehouseSimulation


STATE_COLORS = {
    RobotTaskState.DOCKED: "#2b6cb0",
    RobotTaskState.IDLE: "#718096",
    RobotTaskState.RETURNING_TO_DOCK: "#805ad5",
    RobotTaskState.MOVING_TO_BAY: "#d69e2e",
    RobotTaskState.LOADING: "#dd6b20",
    RobotTaskState.MOVING_TO_STATION: "#38a169",
    RobotTaskState.WAITING_IN_LINE: "#e53e3e",
    RobotTaskState.UNLOADING: "#319795",
}


def render_frame(sim: WarehouseSimulation, ax: Optional[plt.Axes] = None) -> plt.Figure:
    """Render the current simulation state onto a matplotlib figure."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 7.5))
    else:
        fig = ax.figure
        ax.clear()

    wm = sim.world_map
    ax.set_xlim(0, wm.width_m)
    ax.set_ylim(0, wm.height_m)
    ax.set_aspect("equal")
    ax.set_facecolor("#f7fafc")
    ax.set_title(
        f"Factory 2D Simulation | t = {sim.sim_time:.1f}s | "
        f"Deliveries = {sim.orchestrator.completed_deliveries}"
    )

    # Obstacles
    for obs in wm.obstacles:
        w, h = obs.size
        rect = patches.Rectangle(
            (obs.min_x, obs.min_y), w, h, facecolor="#2d3748", edgecolor="#1a202c"
        )
        ax.add_patch(rect)

    # Semantic markers: bays, stations, docks
    for bay_id, data in wm.get_bays().items():
        bx, by = data["pos"]
        ax.plot(bx, by, "s", color="#ecc94b", markersize=10, markeredgecolor="black")
        ax.text(bx, by + 0.14, data.get("material", bay_id), ha="center", fontsize=7)

    for st_id, data in wm.get_delivery_stations().items():
        sx, sy = data["pos"]
        ax.plot(sx, sy, "D", color="#48bb78", markersize=10, markeredgecolor="black")
        ax.text(sx, sy - 0.22, st_id, ha="center", fontsize=7)

    for d_id, data in wm.get_charging_docks().items():
        dx, dy = data["pos"]
        ax.plot(dx, dy, "^", color="#63b3ed", markersize=9, markeredgecolor="black")
        ax.text(dx + 0.16, dy, d_id, va="center", fontsize=7)

    # Robots & ultrasonic rays
    for rid, robot in sim.robots.items():
        state = sim.orchestrator.assignments[rid].state
        color = STATE_COLORS.get(state, "#3182ce")
        circ = patches.Circle(
            (robot.x, robot.y), robot.radius, facecolor=color, edgecolor="black", lw=1.2, zorder=4
        )
        ax.add_patch(circ)

        # Heading indicator
        hx = robot.x + robot.radius * math.cos(robot.theta)
        hy = robot.y + robot.radius * math.sin(robot.theta)
        ax.plot([robot.x, hx], [robot.y, hy], color="white", lw=1.5, zorder=5)

        # Front ultrasonic rays
        if robot.last_ultrasonic is not None:
            sx = robot.x + robot.us_offset_x * math.cos(robot.theta)
            sy = robot.y + robot.us_offset_x * math.sin(robot.theta)
            for rel, dist in zip(robot.last_ultrasonic.angles_rel, robot.last_ultrasonic.rays):
                ang = robot.theta + rel
                ex = sx + min(dist, 0.8) * math.cos(ang)
                ey = sy + min(dist, 0.8) * math.sin(ang)
                ax.plot([sx, ex], [sy, ey], color="#ed8936", alpha=0.35, lw=0.8, zorder=3)

        ax.text(robot.x, robot.y + 0.11, rid.replace("khepera_", "R"), ha="center", fontsize=7, zorder=6)

    return fig
