#!/usr/bin/env python3
"""Interactive 2D Tkinter Test Window v2 for v0.5 CT-SGNN Orchestration.

Visualizes:
- SGNN (snnTorch + PyG), DenseGNN, Greedy, and Hungarian orchestrators on DotWarehouseSim
- Live CT-SGNN Inspector (Spikes & Homeostasis, CT-Membrane, Decision Matrix, Weights)
- Weight selector auto-loading weights/sgnn_jti_best.pt (plus Browse/Refresh)
- Live streamed WaypointCommand paths (MOVE, LOAD, UNLOAD) & 5s robot trails
- Keyboard shortcuts: Space (Play/Pause), N (Step to next decision epoch)
"""

from __future__ import annotations

import collections
import glob
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Deque, Dict, List, Optional, Tuple

import torch

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_inspector import DecisionSnapshot, SGNNInspectorPanel, SGNNProbe
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
)
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator
from sim.world_map import WorldMap

DT = 0.1
TRAIL_MAXLEN = 50  # 5.0s at dt=0.1s
ROBOT_COLORS = ["#e63946", "#2a7de1", "#2a9d8f", "#8338ec", "#f77f00", "#00b4d8"]


class TestWindowV2:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("v0.5 CT-SGNN Warehouse Orchestrator — Test Window v2")
        self.root.geometry("1620x820")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.world_map = WorldMap()
        self.sim = DotWarehouseSim(
            world_map=self.world_map, num_robots=4, max_time=120.0, coarseness=0.3
        )

        self.greedy = GreedyDotOrchestrator()
        self.hungarian = HungarianTeacherOrchestrator()
        self.sgnn_model: Optional[torch.nn.Module] = None
        self.sgnn_policy: Optional[SGNNOrchestratorPolicy] = None
        self.probe = SGNNProbe()

        self.running = False
        self.step_count = 0
        self._last_orch_time = 0.0
        self._last_epoch_captured = False
        self.trails: Dict[int, Deque[Tuple[float, float]]] = {}

        self._build_ui()
        self._bind_shortcuts()
        self._refresh_weights()
        self._reset_sim()

    def _bind_shortcuts(self) -> None:
        self.root.bind("<space>", self._on_space_key)
        self.root.bind("<n>", self._on_next_epoch_key)
        self.root.bind("<N>", self._on_next_epoch_key)

    def _is_text_input_focused(self) -> bool:
        w = self.root.focus_get()
        return isinstance(w, (tk.Entry, ttk.Entry, ttk.Spinbox))

    def _on_space_key(self, _event: tk.Event) -> Optional[str]:
        if self._is_text_input_focused():
            return None
        self._toggle_play()
        return "break"

    def _on_next_epoch_key(self, _event: tk.Event) -> Optional[str]:
        if self._is_text_input_focused():
            return None
        self._step_to_next_epoch()
        return "break"

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # Left: 2D Canvas
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas_w = 700
        self.canvas_h = 620
        self.canvas = tk.Canvas(
            left, width=self.canvas_w, height=self.canvas_h, bg="#1e1e24", highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Middle: Controls & Metrics
        mid = ttk.Frame(main, width=320, padding=(10, 0, 10, 0))
        mid.pack(side=tk.LEFT, fill=tk.Y)

        # Right: Live CT-SGNN Inspector
        insp_frame = ttk.LabelFrame(main, text="Live CT-SGNN Inspector", padding=6)
        insp_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.inspector = SGNNInspectorPanel(insp_frame, probe=self.probe)
        self.inspector.pack(fill=tk.BOTH, expand=True)

        # Orchestrator selection
        orch_frame = ttk.LabelFrame(mid, text="Orchestrator", padding=8)
        orch_frame.pack(fill=tk.X, pady=(0, 8))

        self.orch_var = tk.StringVar(value="SGNN")
        for label in ("SGNN", "Greedy", "Hungarian"):
            ttk.Radiobutton(
                orch_frame, text=label, value=label, variable=self.orch_var
            ).pack(anchor=tk.W)

        # Weights selector
        w_frame = ttk.LabelFrame(mid, text="SGNN Weights (.pt)", padding=8)
        w_frame.pack(fill=tk.X, pady=(0, 8))

        self.weight_var = tk.StringVar(value="")
        self.weight_combo = ttk.Combobox(
            w_frame, textvariable=self.weight_var, state="readonly"
        )
        self.weight_combo.pack(fill=tk.X, pady=(0, 6))
        self.weight_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_weights())

        btn_row = ttk.Frame(w_frame)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Load", command=self._load_selected_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(btn_row, text="Browse...", command=self._browse_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(btn_row, text="Refresh", command=self._refresh_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        self.weight_status = ttk.Label(w_frame, text="Not loaded", foreground="#aaa")
        self.weight_status.pack(anchor=tk.W, pady=(4, 0))

        # Simulation Controls
        ctrl_frame = ttk.LabelFrame(mid, text="Simulation Controls", padding=8)
        ctrl_frame.pack(fill=tk.X, pady=(0, 8))

        c_row = ttk.Frame(ctrl_frame)
        c_row.pack(fill=tk.X, pady=(0, 4))
        self.play_btn = ttk.Button(c_row, text="Play (Space)", command=self._toggle_play)
        self.play_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        ttk.Button(c_row, text="Step", command=self._step_once).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(c_row, text="Reset", command=self._reset_sim).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        ttk.Button(
            ctrl_frame, text="Next Epoch (N)", command=self._step_to_next_epoch
        ).pack(fill=tk.X, pady=(0, 6))

        seed_row = ttk.Frame(ctrl_frame)
        seed_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(seed_row, text="Seed:").pack(side=tk.LEFT)
        self.seed_var = tk.IntVar(value=9001)
        ttk.Entry(seed_row, textvariable=self.seed_var, width=8).pack(side=tk.LEFT, padx=6)
        ttk.Label(seed_row, text="Batches:").pack(side=tk.LEFT)
        self.batches_var = tk.IntVar(value=3)
        ttk.Spinbox(seed_row, from_=1, to=6, textvariable=self.batches_var, width=4).pack(
            side=tk.LEFT, padx=4
        )

        ttk.Label(ctrl_frame, text="Waypoint Coarseness (m):").pack(anchor=tk.W)
        self.coarse_var = tk.DoubleVar(value=0.30)
        ttk.Scale(
            ctrl_frame, from_=0.0, to=1.0, variable=self.coarse_var, orient=tk.HORIZONTAL
        ).pack(fill=tk.X, pady=(0, 6))

        ttk.Label(ctrl_frame, text="Sim Speed (steps/frame):").pack(anchor=tk.W)
        self.speed_var = tk.IntVar(value=1)
        ttk.Scale(
            ctrl_frame, from_=1, to=5, variable=self.speed_var, orient=tk.HORIZONTAL
        ).pack(fill=tk.X)

        # Live Metrics
        m_frame = ttk.LabelFrame(mid, text="Live Metrics", padding=8)
        m_frame.pack(fill=tk.X, pady=(0, 8))

        self.metrics_lbl = ttk.Label(m_frame, text="", justify=tk.LEFT, font=("Consolas", 10))
        self.metrics_lbl.pack(anchor=tk.W)

        # Legend
        leg_frame = ttk.LabelFrame(mid, text="Legend", padding=8)
        leg_frame.pack(fill=tk.X)
        ttk.Label(
            leg_frame,
            text="Solid line: streamed WaypointCommands\n"
                 "Fading tail: 5s robot trajectory\n"
                 "Green sq: Storage Bay | Blue sq: Intake\n"
                 "Space: Pause/Resume | N: Next Epoch",
            justify=tk.LEFT,
        ).pack(anchor=tk.W)

    def _refresh_weights(self) -> None:
        files = sorted(glob.glob("weights/*.pt"))
        self.weight_combo["values"] = files
        if files:
            preferred = "weights/sgnn_jti_best.pt"
            self.weight_var.set(preferred if preferred in files else files[0])
            self._load_selected_weights()
        else:
            self.weight_status.config(text="No .pt files in weights/", foreground="#e63946")

    def _browse_weights(self) -> None:
        path = filedialog.askopenfilename(
            title="Select SGNN Weights",
            initialdir="weights" if os.path.isdir("weights") else ".",
            filetypes=[("PyTorch Weights", "*.pt"), ("All Files", "*.*")],
        )
        if path:
            vals = list(self.weight_combo["values"])
            if path not in vals:
                vals.append(path)
                self.weight_combo["values"] = vals
            self.weight_var.set(path)
            self._load_selected_weights()

    def _load_selected_weights(self) -> None:
        path = self.weight_var.get()
        if not path or not os.path.exists(path):
            self.weight_status.config(text="File not found", foreground="#e63946")
            return
        try:
            state_dict = torch.load(path, map_location=self.device)
            is_dense = not any("lif" in k for k in state_dict.keys())
            if is_dense:
                model: torch.nn.Module = DenseGNNOrchestratorNet(hidden_dim=64).to(self.device)
            else:
                model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.sgnn_model = model
            self.sgnn_policy = SGNNOrchestratorPolicy(
                model=model, device=self.device, deterministic=True
            )
            self.sgnn_policy.reset()
            self.probe.attach(model)
            self.probe.reset()
            self.inspector.set_probe(self.probe)
            self.inspector.reset_view()
            kind = "DenseGNN" if is_dense else "CT-SGNN"
            self.weight_status.config(
                text=f"Loaded [{kind}]: {os.path.basename(path)} ({self.device})",
                foreground="#2a9d8f",
            )
        except Exception as exc:
            messagebox.showerror("Weight Load Error", str(exc))
            self.weight_status.config(text="Load failed", foreground="#e63946")

    def _reset_sim(self) -> None:
        self.running = False
        self.play_btn.config(text="Play (Space)")
        self.step_count = 0
        self._last_orch_time = 0.0
        self._last_epoch_captured = False
        self.sim.coarseness = float(self.coarse_var.get())
        states = self.sim.reset(
            seed=int(self.seed_var.get()),
            num_batches=int(self.batches_var.get()),
            min_items_per_batch=2,
            max_items_per_batch=4,
        )
        if self.sgnn_policy is not None:
            self.sgnn_policy.reset()
        self.probe.reset()
        self.inspector.reset_view()
        self.trails = {
            rid: collections.deque([(st.x, st.y)], maxlen=TRAIL_MAXLEN)
            for rid, st in states.items()
        }
        self._draw()

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.play_btn.config(text="Pause (Space)" if self.running else "Play (Space)")
        if self.running:
            self._loop()

    def _loop(self) -> None:
        if not self.running:
            return
        for _ in range(max(1, int(self.speed_var.get()))):
            if not self._step_once(redraw=False):
                self.running = False
                self.play_btn.config(text="Play (Space)")
                break
        self._draw()
        if self.running:
            self.root.after(40, self._loop)

    def _step_to_next_epoch(self, max_steps: int = 500) -> Optional[DecisionSnapshot]:
        """Step simulation forward until the next decision epoch snapshot, then pause."""
        self.running = False
        self.play_btn.config(text="Play (Space)")
        captured: Optional[DecisionSnapshot] = None
        for _ in range(max_steps):
            alive = self._step_once(redraw=False)
            if self._last_epoch_captured and len(self.probe.history) > 0:
                captured = self.probe.history[-1]
                break
            if not alive:
                break
        self._draw()
        return captured

    def _step_once(self, redraw: bool = True) -> bool:
        self.sim.coarseness = float(self.coarse_var.get())
        self._last_epoch_captured = False
        if self.step_count % 5 == 0:
            choice = self.orch_var.get()
            if choice == "SGNN" and self.sgnn_policy is not None:
                dt_k = max(DT, self.sim.sim_time - self._last_orch_time)
                self._last_orch_time = self.sim.sim_time
                snapshot = self.probe.step_and_capture(self.sgnn_policy, self.sim, dt_k=dt_k)
                if snapshot is not None:
                    self._last_epoch_captured = True
                    self.inspector.update_snapshot(snapshot)
            elif choice == "Hungarian":
                self.hungarian.step_orchestrate(self.sim)
            else:
                self.greedy.step_orchestrate(self.sim)

        info = self.sim.step(dt=DT)
        self.step_count += 1
        for rid, st in info.robot_states.items():
            self.trails[rid].append((st.x, st.y))

        if redraw:
            self._draw()
        return not info.done

    def _w2c(self, x: float, y: float) -> Tuple[float, float]:
        pad = 30.0
        cw = max(100, self.canvas.winfo_width() or self.canvas_w) - 2 * pad
        ch = max(100, self.canvas.winfo_height() or self.canvas_h) - 2 * pad
        sx = cw / self.world_map.width_m
        sy = ch / self.world_map.height_m
        scale = min(sx, sy)
        ox = (cw - self.world_map.width_m * scale) * 0.5 + pad
        oy = (ch - self.world_map.height_m * scale) * 0.5 + pad
        return ox + x * scale, oy + (self.world_map.height_m - y) * scale

    def _draw(self) -> None:
        self.canvas.delete("all")

        # Arena boundary
        x0, y0 = self._w2c(0.0, self.world_map.height_m)
        x1, y1 = self._w2c(self.world_map.width_m, 0.0)
        self.canvas.create_rectangle(x0, y0, x1, y1, outline="#555", width=2)

        # Obstacles
        for obs in self.world_map.obstacles:
            ox0, oy0 = self._w2c(obs.min_x, obs.max_y)
            ox1, oy1 = self._w2c(obs.max_x, obs.min_y)
            self.canvas.create_rectangle(ox0, oy0, ox1, oy1, fill="#3a3a44", outline="#555")

        # Bays & Stations
        for nid, data in self.world_map.nodes.items():
            nx, ny = self._w2c(data["pos"][0], data["pos"][1])
            ntype = data.get("type", "")
            if ntype == "bay":
                self.canvas.create_rectangle(
                    nx - 7, ny - 7, nx + 7, ny + 7, fill="#2a9d8f", outline="#fff"
                )
            elif ntype == "intake":
                self.canvas.create_rectangle(
                    nx - 8, ny - 8, nx + 8, ny + 8, fill="#2a7de1", outline="#fff"
                )

        # Robot trails, streamed waypoints, and robot circles
        states = self.sim.interpreter.get_states()
        for rid, st in states.items():
            color = ROBOT_COLORS[rid % len(ROBOT_COLORS)]
            # Trail
            pts = list(self.trails.get(rid, []))
            if len(pts) >= 2:
                flat = []
                for px, py in pts:
                    cx, cy = self._w2c(px, py)
                    flat.extend([cx, cy])
                self.canvas.create_line(*flat, fill=color, width=1, dash=(2, 3))

            # Streamed WaypointCommand queue
            q = self.sim.interpreter.get_queue(rid)
            if q:
                w_pts = [self._w2c(st.x, st.y)]
                for cmd in q:
                    w_pts.append(self._w2c(cmd.x, cmd.y))
                flat_w = [c for p in w_pts for c in p]
                self.canvas.create_line(*flat_w, fill=color, width=2)
                for cmd in q:
                    wx, wy = self._w2c(cmd.x, cmd.y)
                    r_wp = 4 if cmd.action in ("LOAD", "UNLOAD") else 2
                    self.canvas.create_oval(
                        wx - r_wp, wy - r_wp, wx + r_wp, wy + r_wp, fill=color, outline="#fff"
                    )

            # Robot circle
            rx, ry = self._w2c(st.x, st.y)
            r_px = 11
            self.canvas.create_oval(
                rx - r_px, ry - r_px, rx + r_px, ry + r_px,
                fill=color, outline="#ffd166" if st.carrying else "#ffffff", width=2
            )
            lbl = f"R{rid}" + ("*" if st.carrying else "")
            self.canvas.create_text(rx, ry, text=lbl, fill="#ffffff", font=("Arial", 8, "bold"))

        # Update metrics
        m = self.sim.get_metrics()
        tput = (m.delivered / m.sim_time * 60.0) if m.sim_time > 0 else 0.0
        self.metrics_lbl.config(
            text=(
                f"Orchestrator : {self.orch_var.get()}\n"
                f"Time         : {m.sim_time:5.1f} s\n"
                f"Delivered    : {m.delivered} / {m.total_items} ({m.delivery_rate*100:5.1f}%)\n"
                f"Collisions   : {m.collisions}\n"
                f"Near Misses  : {m.near_misses}\n"
                f"Throughput   : {tput:5.1f} items/min"
            )
        )


def main() -> None:
    root = tk.Tk()
    TestWindowV2(root)
    root.mainloop()


if __name__ == "__main__":
    main()
