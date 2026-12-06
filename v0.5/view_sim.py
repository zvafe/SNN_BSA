#!/usr/bin/env python3
"""Interactive 2D Tkinter Live Viewer for v0.5 JTI Pipera Simulation.

Separates headless simulation/orchestrator state into `SimViewController`
(unit-testable without an X11 display) and Tkinter rendering/controls into
`JTIViewerApp`.

Usage:
    python3 v0.5/view_sim.py --orchestrator sgnn --weights v0.5/weights/sgnn_jti_best.pt --seed 9001
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import random
import sys
from dataclasses import dataclass
from typing import Any, Deque, Dict, List, Optional, Tuple

import torch

# Ensure v0.5/ is on sys.path when invoked from repo root
_V05_DIR = os.path.dirname(os.path.abspath(__file__))
if _V05_DIR not in sys.path:
    sys.path.insert(0, _V05_DIR)

from sim.dot_sim import DotWarehouseSim, StepInfo
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
)
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator
from sim.world_map import DEFAULT_ROADMAP_PATH, WorldMap

DT = 0.1
TRAIL_MAXLEN = 50  # 5.0 s at dt = 0.1 s

ORCH_LABELS = ("CT-SGNN", "Teacher", "Greedy", "Dense GNN")
ORCH_CLI_MAP = {
    "sgnn": "CT-SGNN",
    "ct-sgnn": "CT-SGNN",
    "teacher": "Teacher",
    "hungarian": "Teacher",
    "greedy": "Greedy",
    "dense": "Dense GNN",
    "dense_gnn": "Dense GNN",
}

STATE_COLORS = {
    "IDLE": "#6c757d",
    "MOVING_EMPTY": "#3a86ff",
    "CARRYING_WAVE1": "#2a9d8f",
    "CARRYING_WAVE2": "#f77f00",
    "CHARGING": "#8338ec",
    "WAITING_DC": "#e63946",
    "STALLED": "#d90429",
}


@dataclass
class RobotRenderInfo:
    robot_id: int
    x: float
    y: float
    soc: float
    visual_state: str
    carrying: Optional[str]
    stalled: bool
    queue: List[Any]
    trail: List[Tuple[float, float]]


class SimViewController:
    """Headless simulation & orchestrator controller for the JTI Pipera viewer."""

    def __init__(
        self,
        orchestrator: str = "CT-SGNN",
        weights_path: Optional[str] = None,
        seed: int = 9001,
        num_batches: int = 5,
        roadmap_path: str = DEFAULT_ROADMAP_PATH,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.world_map = WorldMap(roadmap_path=roadmap_path)
        self.sim = DotWarehouseSim(
            world_map=self.world_map,
            num_robots=6,
            max_time=300.0,
            robot_radius=0.067,
            coarseness=0.0,
        )

        self.greedy = GreedyDotOrchestrator()
        self.teacher = HungarianTeacherOrchestrator()
        self.sgnn_policy: Optional[SGNNOrchestratorPolicy] = None
        self.dense_policy: Optional[SGNNOrchestratorPolicy] = None
        self.onnx_session: Any = None
        self.loaded_weights_name: str = "None"

        self.orchestrator: str = orchestrator if orchestrator in ORCH_LABELS else "CT-SGNN"
        self.seed: int = seed
        self.num_batches: int = num_batches
        self.step_count: int = 0
        self.trails: Dict[int, Deque[Tuple[float, float]]] = {}
        self.stalled_until: Dict[int, float] = {}
        self._rng = random.Random(seed)

        if weights_path:
            self.load_weights(weights_path)

        self.reset(seed=self.seed, num_batches=self.num_batches)

    def reset(self, seed: Optional[int] = None, num_batches: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        if num_batches is not None:
            self.num_batches = int(num_batches)

        self.step_count = 0
        self.stalled_until.clear()
        self._rng = random.Random(self.seed)

        states = self.sim.reset(
            seed=self.seed,
            num_robots=6,
            num_batches=self.num_batches,
            jti_shift=True,
        )
        if self.sgnn_policy is not None:
            self.sgnn_policy.reset()
        if self.dense_policy is not None:
            self.dense_policy.reset()

        self.trails = {
            rid: collections.deque([(st.x, st.y)], maxlen=TRAIL_MAXLEN)
            for rid, st in states.items()
        }

    def load_weights(self, path: str) -> str:
        """Load .pt (SGNN or Dense GNN) or .onnx weights. Returns status string."""
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"Weights file not found: {path}")

        basename = os.path.basename(path)
        if path.endswith(".onnx"):
            import onnxruntime as ort

            self.onnx_session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self.loaded_weights_name = f"{basename} (ONNX)"
            return self.loaded_weights_name

        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        is_dense = "dense" in basename.lower() or not any("lif" in k for k in state_dict.keys())

        if is_dense:
            model = DenseGNNOrchestratorNet(hidden_dim=64).to(self.device)
            model.load_state_dict(state_dict)
            model.eval()
            self.dense_policy = SGNNOrchestratorPolicy(
                model=model, device=self.device, deterministic=True
            )
            self.dense_policy.reset()
        else:
            model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(
                self.device
            )
            model.load_state_dict(state_dict)
            model.eval()
            self.sgnn_policy = SGNNOrchestratorPolicy(
                model=model, device=self.device, deterministic=True
            )
            self.sgnn_policy.reset()

        self.loaded_weights_name = f"{basename} ({self.device})"
        return self.loaded_weights_name

    def _run_orchestrator(self) -> None:
        if self.orchestrator == "CT-SGNN" and self.sgnn_policy is not None:
            self.sgnn_policy.step_orchestrate(self.sim, dt_k=DT)
        elif self.orchestrator == "Dense GNN" and self.dense_policy is not None:
            self.dense_policy.step_orchestrate(self.sim, dt_k=DT)
        elif self.orchestrator == "Teacher":
            self.teacher.step_orchestrate(self.sim, dt_k=DT)
        else:
            self.greedy.step_orchestrate(self.sim, dt_k=DT)

    def _update_stalls(self) -> None:
        expired = [rid for rid, t_end in self.stalled_until.items() if self.sim.sim_time >= t_end]
        for rid in expired:
            del self.stalled_until[rid]
            ctrl = self.sim.controller.get_control_state(rid)
            if ctrl.fsm_state == "HOLDING":
                ctrl.fsm_state = "IDLE"

        for rid in self.stalled_until:
            self.sim.interpreter.clear(rid)

    def inject_fault(self, robot_id: Optional[int] = None) -> Optional[int]:
        """Stall a random active robot for 30s (or toggle stall on robot_id)."""
        if robot_id is None:
            active = [
                rid
                for rid in range(self.sim.num_robots)
                if rid not in self.stalled_until
                and self.sim.controller.get_control_state(rid).fsm_state
                in ("MOVING_TO_LOAD", "MOVING_TO_UNLOAD")
            ]
            if not active:
                active = [rid for rid in range(self.sim.num_robots) if rid not in self.stalled_until]
            if not active:
                return None
            robot_id = self._rng.choice(active)

        if robot_id in self.stalled_until:
            del self.stalled_until[robot_id]
            ctrl = self.sim.controller.get_control_state(robot_id)
            if ctrl.fsm_state == "HOLDING":
                ctrl.fsm_state = "IDLE"
            return robot_id

        self.stalled_until[robot_id] = self.sim.sim_time + 30.0
        ctrl = self.sim.controller.get_control_state(robot_id)
        st = self.sim.interpreter.get_states()[robot_id]

        # Atomic lock rollback if not yet carrying
        if st.carrying is None and ctrl.assigned_item_uid is not None:
            item = self.sim.items_by_uid.get(ctrl.assigned_item_uid)
            if item is not None and item.status == "ASSIGNED":
                item.status = "PENDING"
            self.sim.robot_assigned_uid[robot_id] = None
            ctrl.assigned_item_uid = None
            ctrl.target_bay = None
            ctrl.target_intake = None

        ctrl.fsm_state = "HOLDING"
        self.sim.interpreter.clear(robot_id)
        return robot_id

    def step_tick(self, dt: float = DT) -> StepInfo:
        self._update_stalls()
        pending_released = [
            it for it in self.sim.batch_queue.get_pending_items() if it.released
        ]
        # Wake up robots that are only resting at/heading to a dock (not discharged) when tasks exist
        if pending_released:
            for rid in range(self.sim.num_robots):
                if rid in self.stalled_until:
                    continue
                ctrl = self.sim.controller.get_control_state(rid)
                if (
                    ctrl.fsm_state in ("MOVING_TO_DOCK", "CHARGING")
                    and not ctrl.low_battery_emitted
                    and ctrl.soc > self.sim.controller.low_battery_soc
                ):
                    ctrl.fsm_state = "IDLE"
                    ctrl.target_dock = None
                    self.sim.interpreter.clear(rid)

        has_idle = any(
            self.sim.controller.is_available_for_task(rid)
            for rid in range(self.sim.num_robots)
            if rid not in self.stalled_until
        )
        if has_idle and pending_released:
            self._run_orchestrator()
        elif self.step_count % 5 == 0:
            self._run_orchestrator()
            # Between recipes (no released pending items): send idle robots not at a dock to rest at charging docks
            if not pending_released:
                states = self.sim.interpreter.get_states()
                for rid in range(self.sim.num_robots):
                    if rid in self.stalled_until:
                        continue
                    ctrl = self.sim.controller.get_control_state(rid)
                    if ctrl.fsm_state == "IDLE" and not self.sim.interpreter.get_queue(rid):
                        spur = self.sim.controller._get_physical_spur(states[rid])
                        if spur is None or not spur.startswith("dock_"):
                            self.sim.controller.charge(rid)
        info = self.sim.step(dt=dt)
        self.step_count += 1
        for rid, st in info.robot_states.items():
            self.trails[rid].append((st.x, st.y))
        return info

    def step_event(self, dt: float = DT) -> bool:
        """Advance simulation to the next controller scheduling event."""
        self._update_stalls()
        self._run_orchestrator()
        _, _, step_metrics = self.sim.step_until_event(dt=dt, max_wait_s=15.0)
        self.step_count += 1
        states = self.sim.interpreter.get_states()
        for rid, st in states.items():
            self.trails[rid].append((st.x, st.y))
        return not bool(step_metrics.get("done", False))

    def _classify_robot_state(self, rid: int) -> str:
        if rid in self.stalled_until:
            return "STALLED"
        ctrl = self.sim.controller.get_control_state(rid)
        st = self.sim.interpreter.get_states()[rid]
        if ctrl.traffic_held:
            return "WAITING_DC"
        if ctrl.fsm_state in ("CHARGING", "MOVING_TO_DOCK"):
            return "CHARGING"
        if st.carrying is not None:
            item = self.sim.items_by_uid.get(st.carrying)
            if item is not None and item.wave == 2:
                return "CARRYING_WAVE2"
            return "CARRYING_WAVE1"
        if ctrl.fsm_state in ("MOVING_TO_LOAD", "MOVING_TO_UNLOAD") or st.queue_len > 0:
            return "MOVING_EMPTY"
        return "IDLE"

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a complete, UI-agnostic snapshot of simulation state."""
        states = self.sim.interpreter.get_states()
        robots: List[RobotRenderInfo] = []
        locked_spurs: Dict[str, int] = {}

        for rid in sorted(states.keys()):
            st = states[rid]
            phys_spur = self.sim.controller._get_physical_spur(st)
            if phys_spur is not None:
                locked_spurs[phys_spur] = rid
            robots.append(
                RobotRenderInfo(
                    robot_id=rid,
                    x=st.x,
                    y=st.y,
                    soc=self.sim.controller.get_soc(rid),
                    visual_state=self._classify_robot_state(rid),
                    carrying=st.carrying,
                    stalled=(rid in self.stalled_until),
                    queue=self.sim.interpreter.get_queue(rid),
                    trail=list(self.trails.get(rid, [])),
                )
            )

        metrics = self.sim.get_metrics()
        batches_done = sum(1 for b in self.sim.batch_queue.batches if b.is_completed)
        w1_done = sum(
            1 for it in self.sim.items_by_uid.values() if it.wave == 1 and it.status == "COMPLETED"
        )
        w1_tot = sum(1 for it in self.sim.items_by_uid.values() if it.wave == 1)
        w2_done = sum(
            1 for it in self.sim.items_by_uid.values() if it.wave == 2 and it.status == "COMPLETED"
        )
        w2_tot = sum(1 for it in self.sim.items_by_uid.values() if it.wave == 2)

        cp1_starving = any(
            it.wave == 1 and it.released and it.status != "COMPLETED"
            for it in self.sim.items_by_uid.values()
        )
        cp2_starving = any(
            it.wave == 2 and it.released and it.status != "COMPLETED"
            for it in self.sim.items_by_uid.values()
        )

        snn_rate = 0.0
        if self.orchestrator == "CT-SGNN" and self.sgnn_policy is not None:
            snn_rate = self.sgnn_policy.last_mean_rate

        return {
            "robots": robots,
            "dc_occupancy": self.sim.controller.dc_occupancy(),
            "locked_spurs": locked_spurs,
            "cp1_starving": cp1_starving,
            "cp2_starving": cp2_starving,
            "metrics": metrics,
            "batches_done": batches_done,
            "total_batches": len(self.sim.batch_queue.batches),
            "w1_done": w1_done,
            "w1_tot": w1_tot,
            "w2_done": w2_done,
            "w2_tot": w2_tot,
            "snn_rate": snn_rate,
            "items": list(self.sim.items_by_uid.values()),
            "robot_assigned_uid": dict(self.sim.robot_assigned_uid),
        }


class JTIViewerApp:
    """Tkinter 2D live viewer for JTI Pipera simulation."""

    def __init__(self, root: Any, ctrl: SimViewController) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.ctrl = ctrl
        self.root.title("v0.5 JTI Pipera — Interactive Simulation Viewer")
        self.root.geometry("1360x820")

        self.running = False
        self._build_ui()
        self._refresh_weights(auto_load=False)
        self._draw()

    def _build_ui(self) -> None:
        tk, ttk = self.tk, self.ttk
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # Left Panel: 2D Factory Canvas
        left = ttk.Frame(main)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas_w = 900
        self.canvas_h = 520
        self.canvas = tk.Canvas(
            left, width=self.canvas_w, height=self.canvas_h, bg="#181a20", highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # Right Panel: Controls & Telemetry
        right = ttk.Frame(main, width=400, padding=(12, 0, 0, 0))
        right.pack(side=tk.RIGHT, fill=tk.Y)

        # 1. Orchestrator Selector
        orch_frame = ttk.LabelFrame(right, text="Orchestrator", padding=6)
        orch_frame.pack(fill=tk.X, pady=(0, 6))
        self.orch_var = tk.StringVar(value=self.ctrl.orchestrator)
        orch_row = ttk.Frame(orch_frame)
        orch_row.pack(fill=tk.X)
        for idx, label in enumerate(ORCH_LABELS):
            ttk.Radiobutton(
                orch_row,
                text=label,
                value=label,
                variable=self.orch_var,
                command=self._on_orch_change,
            ).grid(row=idx // 2, column=idx % 2, sticky=tk.W, padx=(0, 12))

        # 2. Weights Picker
        w_frame = ttk.LabelFrame(right, text="Weights (.pt / .onnx)", padding=6)
        w_frame.pack(fill=tk.X, pady=(0, 6))
        self.weight_var = tk.StringVar(value="")
        self.weight_combo = ttk.Combobox(w_frame, textvariable=self.weight_var, state="readonly")
        self.weight_combo.pack(fill=tk.X, pady=(0, 4))
        self.weight_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_weights())

        btn_row = ttk.Frame(w_frame)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Load", command=self._load_selected_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        ttk.Button(btn_row, text="Browse...", command=self._browse_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        ttk.Button(btn_row, text="Refresh", command=lambda: self._refresh_weights(True)).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )
        self.weight_status = ttk.Label(
            w_frame, text=f"Loaded: {self.ctrl.loaded_weights_name}", foreground="#2a9d8f"
        )
        self.weight_status.pack(anchor=tk.W, pady=(3, 0))

        # 3. Playback & Scenario Controls
        ctrl_frame = ttk.LabelFrame(right, text="Playback & Scenario Controls", padding=6)
        ctrl_frame.pack(fill=tk.X, pady=(0, 6))

        p_row = ttk.Frame(ctrl_frame)
        p_row.pack(fill=tk.X, pady=(0, 4))
        self.play_btn = ttk.Button(p_row, text="Play", command=self._toggle_play)
        self.play_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(p_row, text="Step", command=self._step_once).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        ttk.Button(p_row, text="Step Event", command=self._step_event).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3)
        )
        ttk.Button(p_row, text="Reset", command=self._reset_sim).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        s_row = ttk.Frame(ctrl_frame)
        s_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(s_row, text="Seed:").pack(side=tk.LEFT)
        self.seed_var = tk.IntVar(value=self.ctrl.seed)
        ttk.Entry(s_row, textvariable=self.seed_var, width=7).pack(side=tk.LEFT, padx=(4, 8))
        ttk.Button(s_row, text="Inject Fault (30s)", command=self._inject_fault).pack(
            side=tk.RIGHT, fill=tk.X, expand=True
        )

        ttk.Label(ctrl_frame, text="Speed (1x - 20x steps/frame):").pack(anchor=tk.W)
        self.speed_var = tk.IntVar(value=2)
        ttk.Scale(ctrl_frame, from_=1, to=20, variable=self.speed_var, orient=tk.HORIZONTAL).pack(
            fill=tk.X, pady=(0, 4)
        )

        t_row = ttk.Frame(ctrl_frame)
        t_row.pack(fill=tk.X)
        self.show_lanes_var = tk.BooleanVar(value=True)
        self.show_wp_var = tk.BooleanVar(value=True)
        self.show_trails_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(t_row, text="Show Lanes", variable=self.show_lanes_var, command=self._draw).pack(side=tk.LEFT)
        ttk.Checkbutton(t_row, text="Show Waypoints", variable=self.show_wp_var, command=self._draw).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(t_row, text="Show Trails", variable=self.show_trails_var, command=self._draw).pack(side=tk.LEFT)

        # 4. Live KPIs Box
        kpi_frame = ttk.LabelFrame(right, text="Live KPIs", padding=6)
        kpi_frame.pack(fill=tk.X, pady=(0, 6))
        self.kpi_lbl = ttk.Label(kpi_frame, text="", justify=tk.LEFT, font=("Consolas", 9))
        self.kpi_lbl.pack(anchor=tk.W)

        # 5. Active Recipe Queue Box
        q_frame = ttk.LabelFrame(right, text="Active Recipe Queue", padding=6)
        q_frame.pack(fill=tk.BOTH, expand=True)
        self.queue_text = tk.Text(
            q_frame, height=10, width=44, font=("Consolas", 8), bg="#14161b", fg="#e0e0e0", state=tk.DISABLED
        )
        self.queue_text.pack(fill=tk.BOTH, expand=True)

    def _on_orch_change(self) -> None:
        self.ctrl.orchestrator = self.orch_var.get()
        self._draw()

    def _refresh_weights(self, auto_load: bool = True) -> None:
        w_dir = os.path.join(_V05_DIR, "weights")
        files = sorted(glob.glob(os.path.join(w_dir, "*.pt")) + glob.glob(os.path.join(w_dir, "*.onnx")))
        self.weight_combo["values"] = files
        if files:
            preferred = os.path.join(w_dir, "sgnn_jti_best.pt")
            self.weight_var.set(preferred if preferred in files else files[0])
            if auto_load:
                self._load_selected_weights()

    def _browse_weights(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(
            title="Select Weights",
            initialdir=os.path.join(_V05_DIR, "weights"),
            filetypes=[("Model Weights", "*.pt *.onnx"), ("All Files", "*.*")],
        )
        if path:
            vals = list(self.weight_combo["values"])
            if path not in vals:
                vals.append(path)
                self.weight_combo["values"] = vals
            self.weight_var.set(path)
            self._load_selected_weights()

    def _load_selected_weights(self) -> None:
        from tkinter import messagebox

        path = self.weight_var.get()
        if not path:
            return
        try:
            status = self.ctrl.load_weights(path)
            self.weight_status.config(text=f"Loaded: {status}", foreground="#2a9d8f")
        except Exception as exc:
            messagebox.showerror("Weight Load Error", str(exc))
            self.weight_status.config(text="Load failed", foreground="#e63946")

    def _reset_sim(self) -> None:
        self.running = False
        self.play_btn.config(text="Play")
        self.ctrl.reset(seed=int(self.seed_var.get()), num_batches=5)
        self._draw()

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.play_btn.config(text="Pause" if self.running else "Play")
        if self.running:
            self._loop()

    def _loop(self) -> None:
        if not self.running:
            return
        for _ in range(max(1, int(self.speed_var.get()))):
            info = self.ctrl.step_tick(dt=DT)
            if info.done:
                self.running = False
                self.play_btn.config(text="Play")
                break
        self._draw()
        if self.running:
            self.root.after(40, self._loop)

    def _step_once(self) -> None:
        self.ctrl.step_tick(dt=DT)
        self._draw()

    def _step_event(self) -> None:
        self.ctrl.step_event(dt=DT)
        self._draw()

    def _inject_fault(self) -> None:
        self.ctrl.inject_fault()
        self._draw()

    def _w2c(self, x: float, y: float) -> Tuple[float, float]:
        pad = 24.0
        wm = self.ctrl.world_map
        cw = max(100, self.canvas.winfo_width() or self.canvas_w) - 2 * pad
        ch = max(100, self.canvas.winfo_height() or self.canvas_h) - 2 * pad
        scale = min(cw / wm.width_m, ch / wm.height_m)
        ox = (cw - wm.width_m * scale) * 0.5 + pad
        oy = (ch - wm.height_m * scale) * 0.5 + pad
        return ox + x * scale, oy + (wm.height_m - y) * scale

    def _scale_px(self) -> float:
        pad = 24.0
        wm = self.ctrl.world_map
        cw = max(100, self.canvas.winfo_width() or self.canvas_w) - 2 * pad
        ch = max(100, self.canvas.winfo_height() or self.canvas_h) - 2 * pad
        return min(cw / wm.width_m, ch / wm.height_m)

    def _draw(self) -> None:
        tk = self.tk
        self.canvas.delete("all")
        wm = self.ctrl.world_map
        snap = self.ctrl.get_snapshot()
        scale = self._scale_px()

        # Arena boundary
        x0, y0 = self._w2c(0.0, wm.height_m)
        x1, y1 = self._w2c(wm.width_m, 0.0)
        self.canvas.create_rectangle(x0, y0, x1, y1, outline="#555b6e", width=2)

        # Delivery Corridor (DC) Highlight — computed dynamically from DC nodes
        dc_nodes = [
            wm.nodes[nid]["pos"]
            for nid in ("dc_west", "dc_east", "dc_w_wb", "dc_e_wb")
            if nid in wm.nodes
        ]
        if dc_nodes:
            dc_occ = snap["dc_occupancy"]
            dc_fill = "#22333b" if dc_occ == 0 else ("#5c4714" if dc_occ == 1 else "#5e191e")
            dc_out = "#3a86ff" if dc_occ == 0 else ("#ffb703" if dc_occ == 1 else "#e63946")
            xs = [p[0] for p in dc_nodes]
            ys = [p[1] for p in dc_nodes]
            dx0, dy0 = self._w2c(min(xs), max(ys))
            dx1, dy1 = self._w2c(max(xs), min(ys))
            self.canvas.create_rectangle(dx0, dy0, dx1, dy1, fill=dc_fill, outline=dc_out, width=2, dash=(4, 2))
            self.canvas.create_text(
                (dx0 + dx1) * 0.5, dy0 + 10, text=f"DC: {dc_occ}/2", fill=dc_out, font=("Arial", 8, "bold")
            )

        # Directed Roadmap Lanes
        if self.show_lanes_var.get():
            for u, v in wm.edges:
                if u in wm.nodes and v in wm.nodes:
                    ux, uy = self._w2c(*wm.nodes[u]["pos"])
                    vx, vy = self._w2c(*wm.nodes[v]["pos"])
                    self.canvas.create_line(
                        ux, uy, vx, vy, fill="#2c313c", width=1, arrow=tk.LAST, arrowshape=(6, 8, 3)
                    )

        # Obstacles
        for obs in wm.obstacles:
            ox0, oy0 = self._w2c(obs.min_x, obs.max_y)
            ox1, oy1 = self._w2c(obs.max_x, obs.min_y)
            self.canvas.create_rectangle(ox0, oy0, ox1, oy1, fill="#343844", outline="#4f5666")
            self.canvas.create_text(
                (ox0 + ox1) * 0.5, (oy0 + oy1) * 0.5, text=obs.name, fill="#adb5bd", font=("Arial", 7)
            )

        # Semantic Zones: Bays, Kitchen, Intakes, Charging Docks
        locked_spurs = snap["locked_spurs"]
        for nid, data in wm.nodes.items():
            nx, ny = self._w2c(data["pos"][0], data["pos"][1])
            ntype = data.get("type", "")
            is_locked = nid in locked_spurs
            if ntype == "bay":
                mat = data.get("material", nid)
                if mat == "kitchen":
                    self.canvas.create_rectangle(
                        nx - 11, ny - 11, nx + 11, ny + 11, fill="#d90429", outline="#ffb703", width=2
                    )
                    self.canvas.create_text(nx, ny, text="K", fill="#ffffff", font=("Arial", 8, "bold"))
                else:
                    out_c = "#ffd166" if is_locked else "#ffffff"
                    self.canvas.create_rectangle(
                        nx - 10, ny - 10, nx + 10, ny + 10, fill="#2a9d8f", outline=out_c, width=2 if is_locked else 1
                    )
                    self.canvas.create_text(nx, ny + 16, text=str(mat), fill="#a8dadc", font=("Arial", 7))
            elif ntype == "intake":
                starving = (nid == "cp1_start" and snap["cp1_starving"]) or (
                    nid == "cp2_in" and snap["cp2_starving"]
                )
                out_c = "#e63946" if starving else "#ffffff"
                self.canvas.create_rectangle(
                    nx - 11, ny - 11, nx + 11, ny + 11, fill="#2a7de1", outline=out_c, width=3 if starving else 1
                )
                self.canvas.create_text(nx, ny - 16, text=nid, fill="#90e0ef", font=("Arial", 7, "bold"))
            elif ntype == "dock":
                dock_lbl = f"D{nid.split('_')[-1]}" if "_" in nid else nid
                self.canvas.create_rectangle(
                    nx - 8, ny - 8, nx + 8, ny + 8, fill="#008b8b", outline="#90e0ef", width=1
                )
                self.canvas.create_text(nx, ny, text=dock_lbl, fill="#ffffff", font=("Arial", 7, "bold"))

        # Dynamic Robot Layer
        r_px = max(6.0, self.ctrl.sim.robot_radius * scale)
        for r in snap["robots"]:
            color = STATE_COLORS.get(r.visual_state, "#6c757d")
            if self.show_trails_var.get() and len(r.trail) >= 2:
                flat = [c for pt in r.trail for c in self._w2c(*pt)]
                self.canvas.create_line(*flat, fill=color, width=1, dash=(2, 3))

            if self.show_wp_var.get() and r.queue:
                w_pts = [self._w2c(r.x, r.y)] + [self._w2c(cmd.x, cmd.y) for cmd in r.queue]
                flat_w = [c for p in w_pts for c in p]
                self.canvas.create_line(*flat_w, fill=color, width=2)
                for cmd in r.queue:
                    wx, wy = self._w2c(cmd.x, cmd.y)
                    r_wp = 4 if cmd.action in ("LOAD", "UNLOAD") else 2
                    self.canvas.create_oval(wx - r_wp, wy - r_wp, wx + r_wp, wy + r_wp, fill=color, outline="#fff")

            rx, ry = self._w2c(r.x, r.y)
            self.canvas.create_oval(
                rx - r_px, ry - r_px, rx + r_px, ry + r_px,
                fill=color, outline="#ffd166" if r.carrying else "#ffffff", width=2
            )
            self.canvas.create_text(rx, ry, text=f"R{r.robot_id}", fill="#ffffff", font=("Arial", 8, "bold"))

            # Battery SoC bar above robot
            bar_w = r_px * 2.0
            bx0, by0 = rx - bar_w * 0.5, ry - r_px - 6
            self.canvas.create_rectangle(bx0, by0, bx0 + bar_w, by0 + 4, fill="#222", outline="#555")
            soc_c = "#2a9d8f" if r.soc > 0.40 else ("#ffb703" if r.soc >= 0.20 else "#e63946")
            self.canvas.create_rectangle(bx0, by0, bx0 + bar_w * max(0.0, min(1.0, r.soc)), by0 + 4, fill=soc_c, outline="")

        # Update KPIs
        m = snap["metrics"]
        self.kpi_lbl.config(
            text=(
                f"Orchestrator   : {self.ctrl.orchestrator}\n"
                f"Sim Time       : {m.sim_time:6.1f} s\n"
                f"Batches Done   : {snap['batches_done']} / {snap['total_batches']}\n"
                f"Wave 1 (CP1)   : {snap['w1_done']} / {snap['w1_tot']}\n"
                f"Wave 2 (CP2)   : {snap['w2_done']} / {snap['w2_tot']}\n"
                f"CP1 Starvation : {m.cp1_starvation_s:6.1f} s\n"
                f"CP2 Starvation : {m.cp2_starvation_s:6.1f} s\n"
                f"DC Wait Time   : {m.dc_wait_time:6.1f} s | Collisions: {m.collisions}\n"
                f"SNN Firing Rate: {snap['snn_rate']:.4f}"
            )
        )

        # Update Active Recipe Queue
        assigned_rev = {uid: rid for rid, uid in snap["robot_assigned_uid"].items() if uid is not None}
        lines = []
        for it in snap["items"]:
            if not it.released and it.status == "PENDING":
                continue
            rid = assigned_rev.get(it.item_uid)
            st_str = f"ASSIGNED [R{rid}]" if it.status == "ASSIGNED" and rid is not None else it.status
            dl_str = ""
            if it.wave == 2 and it.deadline_time is not None and it.status != "COMPLETED":
                dl_str = f" (dl:{it.deadline_time - m.sim_time:+.1f}s)"
            lines.append(f"W{it.wave} {it.item:<10} -> {it.at_location:<9} {st_str}{dl_str}")

        self.queue_text.config(state=tk.NORMAL)
        self.queue_text.delete("1.0", tk.END)
        self.queue_text.insert(tk.END, "\n".join(lines) if lines else "No active items.")
        self.queue_text.config(state=tk.DISABLED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JTI Pipera Interactive Simulation Viewer")
    parser.add_argument(
        "--roadmap",
        type=str,
        default=DEFAULT_ROADMAP_PATH,
        help="Path to roadmap JSON file",
    )
    parser.add_argument("--orchestrator", type=str, default="sgnn", help="sgnn | teacher | greedy | dense")
    parser.add_argument(
        "--weights",
        type=str,
        default=os.path.join(_V05_DIR, "weights", "sgnn_jti_best.pt"),
        help="Path to .pt or .onnx weights",
    )
    parser.add_argument("--seed", type=int, default=9001, help="Random seed")
    return parser.parse_args()


def main() -> None:
    import tkinter as tk

    args = parse_args()
    orch_label = ORCH_CLI_MAP.get(args.orchestrator.lower(), "CT-SGNN")
    weights = args.weights if args.weights and os.path.exists(args.weights) else None
    ctrl = SimViewController(
        orchestrator=orch_label,
        weights_path=weights,
        seed=args.seed,
        roadmap_path=args.roadmap,
    )
    root = tk.Tk()
    JTIViewerApp(root, ctrl)
    root.mainloop()


if __name__ == "__main__":
    main()
