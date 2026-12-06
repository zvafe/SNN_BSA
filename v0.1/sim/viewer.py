"""Lightweight Tkinter 2D live viewer for the Khepera 4 greedy orchestration sim."""

from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk
from typing import Optional

from .orchestrator import RobotTaskState
from .simulation import WarehouseSimulation


STATE_COLORS = {
    RobotTaskState.DOCKED: "#3182ce",
    RobotTaskState.IDLE: "#718096",
    RobotTaskState.RETURNING_TO_DOCK: "#805ad5",
    RobotTaskState.MOVING_TO_BAY: "#d69e2e",
    RobotTaskState.LOADING: "#dd6b20",
    RobotTaskState.MOVING_TO_STATION: "#38a169",
    RobotTaskState.WAITING_IN_LINE: "#e53e3e",
    RobotTaskState.UNLOADING: "#319795",
}


class SimulationViewer:
    """Interactive Tkinter window showing robot motion, ultrasonic cones, and greedy dispatch."""

    def __init__(
        self,
        sim: Optional[WarehouseSimulation] = None,
        scale: float = 105.0,
        seed: int = 42,
    ):
        self.seed = seed
        self.sim = sim or WarehouseSimulation(seed=seed)
        self.scale = scale
        self.dt = 0.05
        self.running = True
        self.speed_mult = 2.0
        self.logged_assignments = 0

        self.root = tk.Tk()
        self.root.title("Khepera 4 Swarm — Greedy Orchestration 2D Viewer")
        self.root.configure(bg="#1a202c")

        w_px = int(self.sim.world_map.width_m * self.scale)
        h_px = int(self.sim.world_map.height_m * self.scale)

        main_frame = tk.Frame(self.root, bg="#1a202c")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Left: 2D Map Canvas
        self.canvas = tk.Canvas(
            main_frame, width=w_px, height=h_px, bg="#f7fafc", highlightthickness=1, highlightbackground="#4a5568"
        )
        self.canvas.pack(side=tk.LEFT, padx=(0, 8))

        # Right: Control & Telemetry Panel
        panel = tk.Frame(main_frame, width=360, bg="#2d3748")
        panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        panel.pack_propagate(False)

        self._build_panel(panel)
        self._draw_static_map()
        self._redraw_dynamic()

    def _to_px(self, x: float, y: float) -> tuple[float, float]:
        h_px = self.sim.world_map.height_m * self.scale
        return (x * self.scale, h_px - y * self.scale)

    def _build_panel(self, panel: tk.Frame) -> None:
        # Controls
        ctrl = tk.Frame(panel, bg="#2d3748")
        ctrl.pack(fill=tk.X, padx=8, pady=8)

        self.play_btn = tk.Button(
            ctrl, text="Pause", width=8, command=self._toggle_play, bg="#3182ce", fg="white", relief=tk.FLAT
        )
        self.play_btn.pack(side=tk.LEFT, padx=2)

        tk.Button(
            ctrl, text="Step", width=6, command=self._step_once, bg="#4a5568", fg="white", relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=2)

        tk.Button(
            ctrl, text="New Random", width=11, command=self._reset_sim, bg="#38a169", fg="white", relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=2)

        # Speed slider
        spd_frame = tk.Frame(panel, bg="#2d3748")
        spd_frame.pack(fill=tk.X, padx=8, pady=(0, 6))
        tk.Label(spd_frame, text="Speed:", bg="#2d3748", fg="#e2e8f0", font=("Sans", 9)).pack(side=tk.LEFT)
        self.speed_var = tk.DoubleVar(value=self.speed_mult)
        tk.Scale(
            spd_frame, from_=0.5, to=8.0, resolution=0.5, orient=tk.HORIZONTAL,
            variable=self.speed_var, bg="#2d3748", fg="#e2e8f0", highlightthickness=0,
            troughcolor="#1a202c", command=lambda v: setattr(self, "speed_mult", float(v))
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Metrics
        self.metrics_lbl = tk.Label(
            panel, text="", justify=tk.LEFT, anchor="w", bg="#1a202c", fg="#90cdf4",
            font=("Monospace", 9), padx=8, pady=6
        )
        self.metrics_lbl.pack(fill=tk.X, padx=8, pady=4)

        # Batch Queue
        tk.Label(panel, text="Batch Queue", bg="#2d3748", fg="#f7fafc", font=("Sans", 10, "bold")).pack(anchor="w", padx=8, pady=(4, 2))
        self.batch_text = tk.Text(
            panel, height=11, bg="#1a202c", fg="#e2e8f0", font=("Monospace", 8), relief=tk.FLAT, wrap=tk.NONE
        )
        self.batch_text.pack(fill=tk.X, padx=8, pady=2)

        # Robot States
        tk.Label(panel, text="Robots (Khepera 4)", bg="#2d3748", fg="#f7fafc", font=("Sans", 10, "bold")).pack(anchor="w", padx=8, pady=(6, 2))
        self.robot_text = tk.Text(
            panel, height=7, bg="#1a202c", fg="#e2e8f0", font=("Monospace", 8), relief=tk.FLAT
        )
        self.robot_text.pack(fill=tk.X, padx=8, pady=2)

        # Greedy Assignment Log
        tk.Label(panel, text="Greedy Dispatch Log", bg="#2d3748", fg="#f7fafc", font=("Sans", 10, "bold")).pack(anchor="w", padx=8, pady=(6, 2))
        self.log_text = tk.Text(
            panel, height=8, bg="#1a202c", fg="#fbd38d", font=("Monospace", 8), relief=tk.FLAT
        )
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=8, pady=(2, 8))

    def _draw_static_map(self) -> None:
        self.canvas.delete("static")
        wm = self.sim.world_map

        # Subtle directed lane edges
        for u, v in wm.edges:
            nu, nv = wm.nodes[u], wm.nodes[v]
            if nu.get("spur") or nv.get("spur"):
                continue
            x1, y1 = self._to_px(*nu["pos"])
            x2, y2 = self._to_px(*nv["pos"])
            self.canvas.create_line(
                x1, y1, x2, y2, fill="#cbd5e0", width=1.5, arrow=tk.LAST, arrowshape=(6, 8, 3), tags="static"
            )

        # Obstacles
        for obs in wm.obstacles:
            x1, y1 = self._to_px(obs.min_x, obs.max_y)
            x2, y2 = self._to_px(obs.max_x, obs.min_y)
            self.canvas.create_rectangle(x1, y1, x2, y2, fill="#2d3748", outline="#1a202c", tags="static")

        # Storage bays
        for bay_id, data in wm.get_bays().items():
            bx, by = self._to_px(*data["pos"])
            self.canvas.create_rectangle(bx - 9, by - 9, bx + 9, by + 9, fill="#ecc94b", outline="black", tags="static")
            self.canvas.create_text(bx, by - 16, text=data.get("material", bay_id), font=("Sans", 7, "bold"), fill="#2d3748", tags="static")

        # Delivery stations + waiting slot markers
        for st_id, data in wm.get_delivery_stations().items():
            sx, sy = self._to_px(*data["pos"])
            self.canvas.create_polygon(sx, sy - 10, sx + 10, sy, sx, sy + 10, sx - 10, sy, fill="#48bb78", outline="black", tags="static")
            self.canvas.create_text(sx, sy + 18, text=st_id, font=("Sans", 7, "bold"), fill="#22543d", tags="static")
            for k in range(1, 5):
                qx, qy = self._to_px(*self.sim.orchestrator.get_station_slot_position(st_id, k))
                self.canvas.create_oval(qx - 3, qy - 3, qx + 3, qy + 3, outline="#a0aec0", tags="static")

        # Charging docks
        for d_id, data in wm.get_charging_docks().items():
            dx, dy = self._to_px(*data["pos"])
            self.canvas.create_polygon(dx, dy - 8, dx + 8, dy + 6, dx - 8, dy + 6, fill="#63b3ed", outline="black", tags="static")
            self.canvas.create_text(dx + 22, dy, text=d_id, font=("Sans", 7), fill="#2a4365", tags="static")

    def _redraw_dynamic(self) -> None:
        self.canvas.delete("dynamic")

        for rid, robot in self.sim.robots.items():
            a = self.sim.orchestrator.assignments[rid]
            color = STATE_COLORS.get(a.state, "#3182ce")
            rx, ry = self._to_px(robot.x, robot.y)
            r_px = robot.radius * self.scale

            # Planned waypoint path
            if a.waypoints:
                pts = [rx, ry]
                for wx, wy in a.waypoints:
                    px, py = self._to_px(wx, wy)
                    pts.extend([px, py])
                self.canvas.create_line(*pts, fill=color, dash=(3, 3), width=1.2, tags="dynamic")

            # Front ultrasonic sensor rays
            if robot.last_ultrasonic is not None:
                sx = robot.x + robot.us_offset_x * math.cos(robot.theta)
                sy = robot.y + robot.us_offset_x * math.sin(robot.theta)
                spx, spy = self._to_px(sx, sy)
                for rel, dist in zip(robot.last_ultrasonic.angles_rel, robot.last_ultrasonic.rays):
                    ang = robot.theta + rel
                    ex, ey = self._to_px(sx + min(dist, 0.9) * math.cos(ang), sy + min(dist, 0.9) * math.sin(ang))
                    self.canvas.create_line(spx, spy, ex, ey, fill="#ed8936", width=1, tags="dynamic")

            # Robot body & heading
            self.canvas.create_oval(
                rx - r_px, ry - r_px, rx + r_px, ry + r_px, fill=color, outline="black", width=1.5, tags="dynamic"
            )
            hx, hy = self._to_px(
                robot.x + robot.radius * math.cos(robot.theta),
                robot.y + robot.radius * math.sin(robot.theta),
            )
            self.canvas.create_line(rx, ry, hx, hy, fill="white", width=2, tags="dynamic")
            self.canvas.create_text(rx, ry - r_px - 7, text=rid.replace("khepera_", "R"), font=("Sans", 7, "bold"), fill="#1a202c", tags="dynamic")

        self._update_panel_text()

    def _update_panel_text(self) -> None:
        m = self.sim.get_metrics()
        status = "DONE" if self.sim.is_done() else ("RUNNING" if self.running else "PAUSED")
        self.metrics_lbl.config(
            text=(
                f"Status: {status}   t = {m['sim_time_s']:.1f}s\n"
                f"Deliveries: {m['completed_deliveries']}   Collisions: {m['total_collisions']}\n"
                f"Min Robot Gap: {m['min_inter_robot_dist_m']:.3f}m"
            )
        )

        # Update Batch Queue display
        self.batch_text.delete("1.0", tk.END)
        for batch in self.sim.batch_queue.batches:
            self.batch_text.insert(tk.END, f"Batch #{batch.batch_id} (Order {batch.queue_order})\n")
            for item in batch.items:
                tag = item.status
                who = f" [{item.assigned_robot.replace('khepera_', 'R')}]" if item.assigned_robot else ""
                self.batch_text.insert(tk.END, f"  - {item.item:<8} -> {item.at_location} ({tag}{who})\n")

        # Update Robot table
        self.robot_text.delete("1.0", tk.END)
        for rid, robot in self.sim.robots.items():
            a = self.sim.orchestrator.assignments[rid]
            us_min = robot.last_ultrasonic.min_distance if robot.last_ultrasonic else 2.0
            short_id = rid.replace("khepera_", "R")
            self.robot_text.insert(
                tk.END, f"{short_id} {a.state.value:<17} us={us_min:.2f}m\n"
            )

        # Append new greedy assignments
        hist = self.sim.orchestrator.assignment_history
        while self.logged_assignments < len(hist):
            ev = hist[self.logged_assignments]
            self.logged_assignments += 1
            short_id = ev["robot_id"].replace("khepera_", "R")
            self.log_text.insert(
                tk.END,
                f"t={ev['time']:.1f}s: {short_id} -> {ev['item']} @ {ev['bay']} (d={ev['distance_m']}m)\n",
            )
            self.log_text.see(tk.END)

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.play_btn.config(text="Pause" if self.running else "Play")

    def _step_once(self) -> None:
        self.running = False
        self.play_btn.config(text="Play")
        self.sim.step(dt=self.dt)
        self._redraw_dynamic()

    def _reset_sim(self) -> None:
        self.seed += 1
        self.sim = WarehouseSimulation(seed=self.seed)
        self.logged_assignments = 0
        self.log_text.delete("1.0", tk.END)
        self.running = True
        self.play_btn.config(text="Pause")
        self._draw_static_map()
        self._redraw_dynamic()

    def _tick(self) -> None:
        if self.running and not self.sim.is_done():
            steps = max(1, int(round(self.speed_mult)))
            for _ in range(steps):
                if not self.sim.is_done():
                    self.sim.step(dt=self.dt)
            self._redraw_dynamic()
        elif self.sim.is_done():
            self._redraw_dynamic()
        self.root.after(33, self._tick)

    def run(self) -> None:
        self.root.after(33, self._tick)
        self.root.mainloop()
