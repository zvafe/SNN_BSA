#!/usr/bin/env python3
"""Interactive 2D Tkinter Test Window v2 for v0.5 CT-SGNN Orchestration.

Modern Dark (High-Legibility) engineering dashboard visualizing:
- SGNN (snnTorch + PyG), DenseGNN, Greedy, and Hungarian orchestrators on DotWarehouseSim
- Live CT-SGNN Inspector (Spikes, CT-Membrane, Decision Matrix, Weights, Live Graph)
- Weight selector auto-loading weights/*.pt (plus Browse/Refresh)
- Cached static warehouse floor + streamed WaypointCommand paths & fading 5s trails
- Keyboard shortcuts: Space (Play/Pause), N (Step to next decision epoch)
"""

from __future__ import annotations

import collections
import glob
import json
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Deque, Dict, Optional, Tuple

import torch

from sim import ui_theme as T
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
DEFAULT_MAP_SCALE_PCT = 100.0
DEFAULT_ROBOT_SCALE_PCT = 100.0
DEFAULT_FONT_BOOST = 2
SETTINGS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gui_settings.json")


class TestWindowV2:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("v0.5 CT-SGNN Warehouse Orchestrator — Test Window v2")
        self.root.geometry("1720x900")
        self.root.minsize(1440, 780)

        self.map_scale_pct: float = DEFAULT_MAP_SCALE_PCT
        self.robot_scale_pct: float = DEFAULT_ROBOT_SCALE_PCT
        self._load_settings()

        self.style = T.apply_dark_theme(self.root)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.world_map = WorldMap()
        self.sim = DotWarehouseSim(
            world_map=self.world_map, num_robots=6, max_time=450.0, coarseness=0.0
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
        self._static_cache_size: Tuple[int, int] = (0, 0)
        self.trails: Dict[int, Deque[Tuple[float, float]]] = {}

        self._build_menubar()
        self._build_ui()
        self._bind_shortcuts()
        self._refresh_weights()
        self._reset_sim()

    def _load_settings(self) -> None:
        if not os.path.exists(SETTINGS_PATH):
            return
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.map_scale_pct = max(25.0, min(300.0, float(data.get("map_scale_pct", DEFAULT_MAP_SCALE_PCT))))
            self.robot_scale_pct = max(25.0, min(300.0, float(data.get("robot_scale_pct", DEFAULT_ROBOT_SCALE_PCT))))
            T.set_font_boost(int(data.get("font_boost", DEFAULT_FONT_BOOST)))
        except Exception:
            pass

    def _save_settings(self) -> None:
        data = {
            "map_scale_pct": round(float(self.map_scale_pct), 1),
            "robot_scale_pct": round(float(self.robot_scale_pct), 1),
            "font_boost": int(T.get_font_boost()),
        }
        try:
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def _build_menubar(self) -> None:
        menubar = tk.Menu(
            self.root,
            bg=T.BG_CARD,
            fg=T.TEXT_PRIMARY,
            activebackground=T.BG_HOVER,
            activeforeground=T.TEXT_PRIMARY,
            bd=0,
            relief=tk.FLAT,
        )
        options_menu = tk.Menu(
            menubar,
            tearoff=0,
            bg=T.BG_CARD,
            fg=T.TEXT_PRIMARY,
            activebackground=T.ACCENT_PRIMARY_BTN,
            activeforeground="#FFFFFF",
            bd=1,
        )
        options_menu.add_command(
            label="Map & Robot Size...",
            command=self._open_size_options_dialog,
        )
        options_menu.add_separator()
        options_menu.add_command(
            label="Increase Font (+1 pt)",
            command=lambda: self._adjust_font_boost(1),
        )
        options_menu.add_command(
            label="Decrease Font (-1 pt)",
            command=lambda: self._adjust_font_boost(-1),
        )
        options_menu.add_command(
            label="Reset Font (Default)",
            command=lambda: self._adjust_font_boost(None),
        )
        menubar.add_cascade(label="Options", menu=options_menu)
        self.root.config(menu=menubar)

    def _adjust_font_boost(self, delta: Optional[int]) -> None:
        if delta is None:
            T.set_font_boost(DEFAULT_FONT_BOOST)
        else:
            T.set_font_boost(T.get_font_boost() + delta)
        self._save_settings()
        self.style = T.apply_dark_theme(self.root)
        self._draw(force_static=True)
        if self.inspector._current_snapshot is not None:
            self.inspector._render_snapshot(self.inspector._current_snapshot)
        self.inspector.refresh_weights()

    def _open_size_options_dialog(self) -> None:
        dlg = tk.Toplevel(self.root)
        dlg.title("Display Options — Map & Robot Size")
        dlg.configure(bg=T.BG_APP)
        dlg.resizable(False, False)
        dlg.transient(self.root)
        dlg.grab_set()

        card = T.DarkCard(dlg, title="Scale Settings (%)", pad=14)
        card.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        map_var = tk.StringVar(value=f"{self.map_scale_pct:.1f}")
        rob_var = tk.StringVar(value=f"{self.robot_scale_pct:.1f}")

        r1 = tk.Frame(card.body, bg=T.BG_CARD)
        r1.pack(fill=tk.X, pady=4)
        tk.Label(
            r1, text="Map Size (%):", bg=T.BG_CARD, fg=T.TEXT_PRIMARY, font=T.font_sans(10)
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Entry(r1, textvariable=map_var, width=8).pack(side=tk.LEFT)
        tk.Label(
            r1,
            text=f"(Default: {DEFAULT_MAP_SCALE_PCT:.1f}%)",
            bg=T.BG_CARD,
            fg=T.TEXT_MUTED,
            font=T.font_mono(9),
        ).pack(side=tk.LEFT, padx=(8, 0))

        r2 = tk.Frame(card.body, bg=T.BG_CARD)
        r2.pack(fill=tk.X, pady=4)
        tk.Label(
            r2, text="Robot Size (%):", bg=T.BG_CARD, fg=T.TEXT_PRIMARY, font=T.font_sans(10)
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Entry(r2, textvariable=rob_var, width=8).pack(side=tk.LEFT)
        tk.Label(
            r2,
            text=f"(Default: {DEFAULT_ROBOT_SCALE_PCT:.1f}%)",
            bg=T.BG_CARD,
            fg=T.TEXT_MUTED,
            font=T.font_mono(9),
        ).pack(side=tk.LEFT, padx=(8, 0))

        btn_row = tk.Frame(card.body, bg=T.BG_CARD)
        btn_row.pack(fill=tk.X, pady=(12, 0))

        def _apply(close: bool = False) -> None:
            try:
                m_val = float(map_var.get())
                r_val = float(rob_var.get())
            except ValueError:
                messagebox.showerror("Invalid Value", "Please enter numeric percentages (e.g. 100.0).", parent=dlg)
                return
            self.map_scale_pct = max(25.0, min(300.0, m_val))
            self.robot_scale_pct = max(25.0, min(300.0, r_val))
            self._save_settings()
            self._draw(force_static=True)
            if close:
                dlg.destroy()

        def _reset_defaults() -> None:
            map_var.set(f"{DEFAULT_MAP_SCALE_PCT:.1f}")
            rob_var.set(f"{DEFAULT_ROBOT_SCALE_PCT:.1f}")
            _apply(close=False)

        ttk.Button(btn_row, text="Reset Defaults", command=_reset_defaults).pack(
            side=tk.LEFT, padx=(0, 6)
        )
        ttk.Button(btn_row, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT)
        ttk.Button(
            btn_row, text="Apply & Save", style="Primary.TButton", command=lambda: _apply(True)
        ).pack(side=tk.RIGHT, padx=(0, 6))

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
        main = tk.Frame(self.root, bg=T.BG_APP, padx=10, pady=10)
        main.pack(fill=tk.BOTH, expand=True)

        paned = tk.PanedWindow(
            main,
            orient=tk.HORIZONTAL,
            bg=T.BG_APP,
            sashwidth=6,
            sashrelief=tk.FLAT,
            bd=0,
            opaqueresize=True,
        )
        paned.pack(fill=tk.BOTH, expand=True)

        # Left Pane: Warehouse Simulation Canvas inside a DarkCard
        left_card = T.DarkCard(paned, title="Warehouse Floor  —  2-Wave Arena", pad=8)

        self.canvas_w = 640
        self.canvas_h = 680
        self.canvas = tk.Canvas(
            left_card.body,
            width=self.canvas_w,
            height=self.canvas_h,
            bg=T.BG_CANVAS,
            highlightbackground=T.BORDER,
            highlightthickness=1,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # Center Pane: Controls, Metrics & Legend
        mid = tk.Frame(paned, bg=T.BG_APP, width=360)
        mid.pack_propagate(False)

        # Right Pane: Live CT-SGNN Inspector inside a flush DarkCard
        right_card = T.DarkCard(paned, title=None, pad=0)
        self.inspector = SGNNInspectorPanel(right_card.body, probe=self.probe)
        self.inspector.pack(fill=tk.BOTH, expand=True)

        paned.add(left_card, minsize=280, stretch="always")
        paned.add(mid, minsize=260, width=360, stretch="never")
        paned.add(right_card, minsize=320, stretch="always")

        # --- Card 1: Orchestrator (Segmented Toggle Pills) ---
        orch_card = T.DarkCard(mid, title="Orchestrator", pad=8)
        orch_card.pack(fill=tk.X, pady=(0, 6))

        self.orch_var = tk.StringVar(value="SGNN")
        pill_bar = tk.Frame(
            orch_card.body,
            bg=T.BG_INPUT,
            highlightbackground=T.BORDER,
            highlightthickness=1,
            padx=2,
            pady=2,
        )
        pill_bar.pack(fill=tk.X)
        self._orch_pills: Dict[str, tk.Label] = {}
        for label in ("SGNN", "Greedy", "Hungarian"):
            pill = tk.Label(
                pill_bar,
                text=label,
                font=T.font_sans(9, "bold"),
                pady=4,
                cursor="hand2",
            )
            pill.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=1)
            pill.bind("<Button-1>", lambda _e, val=label: self._select_orchestrator(val))
            self._orch_pills[label] = pill
        self._update_orch_pills()

        # --- Card 2: SGNN Weights (.pt) ---
        w_card = T.DarkCard(mid, title="SGNN Weights (.pt)", pad=8)
        w_card.pack(fill=tk.X, pady=(0, 6))

        self.weight_var = tk.StringVar(value="")
        self.weight_combo = ttk.Combobox(
            w_card.body, textvariable=self.weight_var, state="readonly"
        )
        self.weight_combo.pack(fill=tk.X, pady=(0, 5))
        self.weight_combo.bind("<<ComboboxSelected>>", lambda _e: self._load_selected_weights())

        btn_row = tk.Frame(w_card.body, bg=T.BG_CARD)
        btn_row.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(btn_row, text="Load", command=self._load_selected_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(btn_row, text="Browse...", command=self._browse_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(btn_row, text="Refresh", command=self._refresh_weights).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        self.weight_status = tk.Label(
            w_card.body,
            text="Not loaded",
            bg=T.BG_INPUT,
            fg=T.TEXT_MUTED,
            font=T.font_mono(8, "bold"),
            padx=8,
            pady=4,
            anchor=tk.W,
            highlightbackground=T.BORDER,
            highlightthickness=1,
        )
        self.weight_status.pack(fill=tk.X)

        # --- Card 3: Simulation Controls ---
        ctrl_card = T.DarkCard(mid, title="Simulation Controls", pad=8)
        ctrl_card.pack(fill=tk.X, pady=(0, 6))

        self.play_btn = ttk.Button(
            ctrl_card.body,
            text="Play  (Space)",
            style="Primary.TButton",
            command=self._toggle_play,
        )
        self.play_btn.pack(fill=tk.X, pady=(0, 5))

        c_row = tk.Frame(ctrl_card.body, bg=T.BG_CARD)
        c_row.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(c_row, text="Step", command=self._step_once).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(c_row, text="Next Epoch (N)", command=self._step_to_next_epoch).pack(
            side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4)
        )
        ttk.Button(c_row, text="Reset", command=self._reset_sim).pack(
            side=tk.LEFT, expand=True, fill=tk.X
        )

        seed_row = tk.Frame(ctrl_card.body, bg=T.BG_CARD)
        seed_row.pack(fill=tk.X, pady=(2, 6))
        tk.Label(
            seed_row, text="Seed", bg=T.BG_CARD, fg=T.TEXT_MUTED, font=T.font_sans(9)
        ).pack(side=tk.LEFT)
        self.seed_var = tk.IntVar(value=9001)
        ttk.Entry(seed_row, textvariable=self.seed_var, width=8).pack(side=tk.LEFT, padx=(6, 12))
        tk.Label(
            seed_row, text="Batches", bg=T.BG_CARD, fg=T.TEXT_MUTED, font=T.font_sans(9)
        ).pack(side=tk.LEFT)
        self.batches_var = tk.IntVar(value=5)
        ttk.Spinbox(seed_row, from_=1, to=6, textvariable=self.batches_var, width=5).pack(
            side=tk.LEFT, padx=(6, 0)
        )

        self.jti_shift_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl_card.body,
            text="JTI 2-Wave Shift (6 robots, 450s)",
            variable=self.jti_shift_var,
            command=self._reset_sim,
        ).pack(anchor=tk.W, pady=(0, 6))

        # Waypoint Coarseness slider with live value readout
        coarse_hdr = tk.Frame(ctrl_card.body, bg=T.BG_CARD)
        coarse_hdr.pack(fill=tk.X)
        tk.Label(
            coarse_hdr, text="Waypoint Coarseness", bg=T.BG_CARD, fg=T.TEXT_MUTED, font=T.font_sans(9)
        ).pack(side=tk.LEFT)
        self.coarse_val_lbl = tk.Label(
            coarse_hdr, text="0.00 m", bg=T.BG_CARD, fg=T.ACCENT_CYAN, font=T.font_mono(9, "bold")
        )
        self.coarse_val_lbl.pack(side=tk.RIGHT)
        self.coarse_var = tk.DoubleVar(value=0.0)
        ttk.Scale(
            ctrl_card.body,
            from_=0.0,
            to=1.0,
            variable=self.coarse_var,
            orient=tk.HORIZONTAL,
            command=lambda v: self.coarse_val_lbl.config(text=f"{float(v):.2f} m"),
        ).pack(fill=tk.X, pady=(2, 6))

        # Sim Speed slider with live value readout
        speed_hdr = tk.Frame(ctrl_card.body, bg=T.BG_CARD)
        speed_hdr.pack(fill=tk.X)
        tk.Label(
            speed_hdr, text="Sim Speed (steps/frame)", bg=T.BG_CARD, fg=T.TEXT_MUTED, font=T.font_sans(9)
        ).pack(side=tk.LEFT)
        self.speed_val_lbl = tk.Label(
            speed_hdr, text="1x", bg=T.BG_CARD, fg=T.ACCENT_CYAN, font=T.font_mono(9, "bold")
        )
        self.speed_val_lbl.pack(side=tk.RIGHT)
        self.speed_var = tk.IntVar(value=1)
        ttk.Scale(
            ctrl_card.body,
            from_=1,
            to=5,
            variable=self.speed_var,
            orient=tk.HORIZONTAL,
            command=lambda v: self.speed_val_lbl.config(text=f"{int(round(float(v)))}x"),
        ).pack(fill=tk.X, pady=(2, 0))

        # --- Card 4: Live Metrics (Structured 2-Column Grid + Progress Bar) ---
        m_card = T.DarkCard(mid, title="Live Metrics", pad=8)
        m_card.pack(fill=tk.X, pady=(0, 6))

        self._metric_vals: Dict[str, tk.Label] = {}
        metric_rows = (
            ("orchestrator", "Orchestrator"),
            ("sim_time", "Sim Time"),
            ("delivered", "Delivered"),
            ("collisions", "Collisions"),
            ("near_misses", "Near Misses"),
            ("throughput", "Throughput"),
        )
        for key, label_txt in metric_rows:
            row = tk.Frame(m_card.body, bg=T.BG_CARD)
            row.pack(fill=tk.X, pady=1)
            tk.Label(
                row, text=label_txt, bg=T.BG_CARD, fg=T.TEXT_MUTED, font=T.font_sans(9)
            ).pack(side=tk.LEFT)
            val_lbl = tk.Label(
                row, text="--", bg=T.BG_CARD, fg=T.TEXT_PRIMARY, font=T.font_mono(9, "bold")
            )
            val_lbl.pack(side=tk.RIGHT)
            self._metric_vals[key] = val_lbl
            if key == "delivered":
                self.delivery_bar = tk.Canvas(
                    m_card.body, height=6, bg=T.BG_INPUT, highlightthickness=0
                )
                self.delivery_bar.pack(fill=tk.X, pady=(2, 3))

        # --- Card 5: Visual Legend ---
        leg_card = T.DarkCard(mid, title="Legend & Shortcuts", pad=8)
        leg_card.pack(fill=tk.X)

        leg_cv = tk.Canvas(leg_card.body, height=78, bg=T.BG_CARD, highlightthickness=0)
        leg_cv.pack(fill=tk.X)
        leg_cv.create_line(4, 10, 26, 10, fill=T.ACCENT_CYAN, width=2.5)
        leg_cv.create_text(
            34, 10, text="Streamed Waypoints", fill=T.TEXT_PRIMARY, anchor=tk.W, font=T.font_sans(9)
        )
        leg_cv.create_line(4, 28, 26, 28, fill=T.TEXT_MUTED, width=1.8, dash=(3, 3))
        leg_cv.create_text(
            34, 28, text="5s Robot Trajectory", fill=T.TEXT_PRIMARY, anchor=tk.W, font=T.font_sans(9)
        )
        leg_cv.create_rectangle(
            6, 42, 18, 54, fill=T.ACCENT_EMERALD_BG, outline=T.ACCENT_EMERALD, width=1.8
        )
        leg_cv.create_text(
            26, 48, text="Storage Bay", fill=T.TEXT_PRIMARY, anchor=tk.W, font=T.font_sans(9)
        )
        leg_cv.create_rectangle(
            142, 42, 154, 54, fill=T.ACCENT_BLUE_BG, outline=T.ACCENT_BLUE, width=1.8
        )
        leg_cv.create_text(
            162, 48, text="Intake", fill=T.TEXT_PRIMARY, anchor=tk.W, font=T.font_sans(9)
        )
        leg_cv.create_text(
            4, 68,
            text="[Space] Play/Pause   [N] Next Epoch",
            fill=T.TEXT_MUTED,
            anchor=tk.W,
            font=T.font_mono(8, "bold"),
        )

    def _select_orchestrator(self, value: str) -> None:
        self.orch_var.set(value)
        self._update_orch_pills()
        self._update_metrics_display()

    def _update_orch_pills(self) -> None:
        active = self.orch_var.get()
        for name, pill in self._orch_pills.items():
            if name == active:
                pill.configure(bg=T.ACCENT_PRIMARY_BTN, fg="#FFFFFF")
            else:
                pill.configure(bg=T.BG_INPUT, fg=T.TEXT_MUTED)

    def _refresh_weights(self) -> None:
        files = sorted(glob.glob("weights/*.pt"))
        self.weight_combo["values"] = files
        if files:
            preferred = "weights/sgnn_jti_best.pt"
            self.weight_var.set(preferred if preferred in files else files[0])
            self._load_selected_weights()
        else:
            self.weight_status.config(
                text="No .pt files in weights/",
                bg=T.ACCENT_CORAL_BG,
                fg=T.ACCENT_CORAL,
                highlightbackground=T.ACCENT_CORAL,
            )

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
            self.weight_status.config(
                text="File not found",
                bg=T.ACCENT_CORAL_BG,
                fg=T.ACCENT_CORAL,
                highlightbackground=T.ACCENT_CORAL,
            )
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
                text=f"● {kind} loaded ({self.device})",
                bg=T.ACCENT_EMERALD_BG,
                fg=T.ACCENT_EMERALD,
                highlightbackground=T.ACCENT_EMERALD,
            )
        except Exception as exc:
            messagebox.showerror("Weight Load Error", str(exc))
            self.weight_status.config(
                text="Load failed",
                bg=T.ACCENT_CORAL_BG,
                fg=T.ACCENT_CORAL,
                highlightbackground=T.ACCENT_CORAL,
            )

    def _set_play_button_state(self, running: bool) -> None:
        if running:
            self.play_btn.config(text="Pause  (Space)", style="Pause.TButton")
        else:
            self.play_btn.config(text="Play  (Space)", style="Primary.TButton")

    def _reset_sim(self) -> None:
        self.running = False
        self._set_play_button_state(False)
        self.step_count = 0
        self._last_orch_time = 0.0
        self._last_epoch_captured = False
        self._static_cache_size = (0, 0)
        self.sim.coarseness = float(self.coarse_var.get())
        states = self.sim.reset(
            seed=int(self.seed_var.get()),
            num_batches=int(self.batches_var.get()),
            min_items_per_batch=2,
            max_items_per_batch=4,
            jti_shift=bool(self.jti_shift_var.get()),
        )
        if self.sgnn_policy is not None:
            self.sgnn_policy.reset()
        self.probe.reset()
        self.inspector.reset_view()
        self.trails = {
            rid: collections.deque([(st.x, st.y)], maxlen=TRAIL_MAXLEN)
            for rid, st in states.items()
        }
        self._draw(force_static=True)

    def _toggle_play(self) -> None:
        self.running = not self.running
        self._set_play_button_state(self.running)
        if self.running:
            self._loop()

    def _loop(self) -> None:
        if not self.running:
            return
        for _ in range(max(1, int(self.speed_var.get()))):
            if not self._step_once(redraw=False):
                self.running = False
                self._set_play_button_state(False)
                break
        self._draw()
        if self.running:
            self.root.after(40, self._loop)

    def _step_to_next_epoch(self, max_steps: int = 500) -> Optional[DecisionSnapshot]:
        """Step simulation forward until the next decision epoch snapshot, then pause."""
        self.running = False
        self._set_play_button_state(False)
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

    def _on_canvas_configure(self, _event: tk.Event) -> None:
        self._draw(force_static=True)

    def _px_per_m(self) -> float:
        pad = 28.0
        cw = max(120, self.canvas.winfo_width() or self.canvas_w) - 2 * pad
        ch = max(120, self.canvas.winfo_height() or self.canvas_h) - 2 * pad
        sx = cw / self.world_map.width_m
        sy = ch / self.world_map.height_m
        return min(sx, sy) * (self.map_scale_pct / 100.0)

    def _w2c(self, x: float, y: float) -> Tuple[float, float]:
        pad = 28.0
        cw = max(120, self.canvas.winfo_width() or self.canvas_w) - 2 * pad
        ch = max(120, self.canvas.winfo_height() or self.canvas_h) - 2 * pad
        scale = self._px_per_m()
        ox = (cw - self.world_map.width_m * scale) * 0.5 + pad
        oy = (ch - self.world_map.height_m * scale) * 0.5 + pad
        return ox + x * scale, oy + (self.world_map.height_m - y) * scale

    def _draw_static_layer(self) -> None:
        self.canvas.delete("static")
        cw = max(120, self.canvas.winfo_width() or self.canvas_w)
        ch = max(120, self.canvas.winfo_height() or self.canvas_h)
        self._static_cache_size = (cw, ch)

        x0, y0 = self._w2c(0.0, self.world_map.height_m)
        x1, y1 = self._w2c(self.world_map.width_m, 0.0)

        # Subtle coordinate grid every 2.0m
        gx = 2.0
        while gx < self.world_map.width_m:
            cx, _ = self._w2c(gx, 0.0)
            self.canvas.create_line(cx, y0, cx, y1, fill=T.GRID_LINE, width=1, tags="static")
            gx += 2.0
        gy = 2.0
        while gy < self.world_map.height_m:
            _, cy = self._w2c(0.0, gy)
            self.canvas.create_line(x0, cy, x1, cy, fill=T.GRID_LINE, width=1, tags="static")
            gy += 2.0

        # Highlight Delivery Corridor (DC) zone
        ctrl = getattr(self.sim, "controller", None)
        if ctrl is not None:
            dc_x0, dc_y0 = self._w2c(ctrl.dc_x_min, ctrl.dc_y_max)
            dc_x1, dc_y1 = self._w2c(ctrl.dc_x_max, ctrl.dc_y_min)
            self.canvas.create_rectangle(
                dc_x0, dc_y0, dc_x1, dc_y1,
                fill=T.blend_hex(T.BG_CANVAS, T.ACCENT_AMBER, 0.14),
                outline=T.ACCENT_AMBER,
                dash=(4, 3),
                width=1.5,
                tags="static",
            )

        # Arena boundary
        self.canvas.create_rectangle(
            x0, y0, x1, y1, outline=T.WALL_OUTLINE, width=2, tags="static"
        )

        # Obstacles
        for obs in self.world_map.obstacles:
            ox0, oy0 = self._w2c(obs.min_x, obs.max_y)
            ox1, oy1 = self._w2c(obs.max_x, obs.min_y)
            self.canvas.create_rectangle(
                ox0, oy0, ox1, oy1,
                fill=T.WALL_FILL, outline=T.WALL_OUTLINE, width=1.5, tags="static"
            )

        # Bays & Intake Stations
        for _nid, data in self.world_map.nodes.items():
            nx, ny = self._w2c(data["pos"][0], data["pos"][1])
            ntype = data.get("type", "")
            if ntype == "bay":
                self.canvas.create_rectangle(
                    nx - 8, ny - 8, nx + 8, ny + 8,
                    fill=T.ACCENT_EMERALD_BG, outline=T.ACCENT_EMERALD, width=2, tags="static"
                )
            elif ntype == "intake":
                self.canvas.create_rectangle(
                    nx - 9, ny - 9, nx + 9, ny + 9,
                    fill=T.ACCENT_BLUE_BG, outline=T.ACCENT_BLUE, width=2, tags="static"
                )

    def _draw(self, force_static: bool = False) -> None:
        cur_size = (
            max(120, self.canvas.winfo_width() or self.canvas_w),
            max(120, self.canvas.winfo_height() or self.canvas_h),
        )
        if force_static or cur_size != self._static_cache_size:
            self._draw_static_layer()

        self.canvas.delete("dynamic")
        states = self.sim.interpreter.get_states()

        for rid, st in states.items():
            color = T.ROBOT_COLORS[rid % len(T.ROBOT_COLORS)]

            # Smooth stepped color-fading 5s trail
            pts = list(self.trails.get(rid, []))
            if len(pts) >= 2:
                n_seg = len(pts) - 1
                # Group into ~6 fade buckets for fast canvas rendering
                buckets = min(6, n_seg)
                for b in range(buckets):
                    i0 = int(b * n_seg / buckets)
                    i1 = max(i0 + 1, int((b + 1) * n_seg / buckets))
                    fade_t = (b + 1) / buckets
                    seg_col = T.blend_hex(T.BG_CANVAS, color, 0.20 + 0.65 * fade_t)
                    flat = []
                    for px, py in pts[i0 : i1 + 1]:
                        cx, cy = self._w2c(px, py)
                        flat.extend([cx, cy])
                    if len(flat) >= 4:
                        self.canvas.create_line(
                            *flat, fill=seg_col, width=1.8, tags="dynamic"
                        )

            # Streamed WaypointCommand queue
            q = self.sim.interpreter.get_queue(rid)
            if q:
                w_pts = [self._w2c(st.x, st.y)]
                for cmd in q:
                    w_pts.append(self._w2c(cmd.x, cmd.y))
                flat_w = [c for p in w_pts for c in p]
                self.canvas.create_line(
                    *flat_w, fill=color, width=2.4, tags="dynamic"
                )
                for cmd in q:
                    wx, wy = self._w2c(cmd.x, cmd.y)
                    r_wp = 4.5 if cmd.action in ("LOAD", "UNLOAD") else 2.5
                    self.canvas.create_oval(
                        wx - r_wp, wy - r_wp, wx + r_wp, wy + r_wp,
                        fill=color, outline=T.TEXT_PRIMARY, width=1, tags="dynamic"
                    )

            # Robot circle with subtle outer glow ring (scaled to true metric robot_radius)
            rx, ry = self._w2c(st.x, st.y)
            r_px = max(
                5,
                int(round(self.sim.robot_radius * self._px_per_m() * (self.robot_scale_pct / 100.0))),
            )
            glow_col = T.blend_hex(T.BG_CANVAS, color, 0.35)
            self.canvas.create_oval(
                rx - r_px - 3, ry - r_px - 3, rx + r_px + 3, ry + r_px + 3,
                outline=glow_col, width=2.5, tags="dynamic"
            )
            self.canvas.create_oval(
                rx - r_px, ry - r_px, rx + r_px, ry + r_px,
                fill=color,
                outline=T.ACCENT_AMBER if st.carrying else T.TEXT_PRIMARY,
                width=2.0,
                tags="dynamic",
            )
            lbl = f"R{rid}" + ("*" if st.carrying else "")
            self.canvas.create_text(
                rx, ry,
                text=lbl,
                fill="#FFFFFF",
                font=T.font_mono(8, "bold"),
                tags="dynamic",
            )

        self._update_metrics_display()

    def _update_metrics_display(self) -> None:
        m = self.sim.get_metrics()
        tput = (m.delivered / m.sim_time * 60.0) if m.sim_time > 0 else 0.0
        self._metric_vals["orchestrator"].config(text=self.orch_var.get(), fg=T.ACCENT_CYAN)
        self._metric_vals["sim_time"].config(text=f"{m.sim_time:5.1f} s")
        self._metric_vals["delivered"].config(
            text=f"{m.delivered} / {m.total_items} ({m.delivery_rate * 100:4.1f}%)",
            fg=T.ACCENT_EMERALD if m.delivered > 0 else T.TEXT_PRIMARY,
        )
        self._metric_vals["collisions"].config(
            text=str(m.collisions),
            fg=T.ACCENT_EMERALD if m.collisions == 0 else T.ACCENT_CORAL,
        )
        self._metric_vals["near_misses"].config(
            text=str(m.near_misses),
            fg=T.ACCENT_AMBER if m.near_misses > 0 else T.TEXT_PRIMARY,
        )
        self._metric_vals["throughput"].config(text=f"{tput:5.1f} /min")

        # Update inline delivery progress bar
        self.delivery_bar.delete("all")
        bw = max(80, self.delivery_bar.winfo_width() or 280)
        frac = max(0.0, min(1.0, m.delivery_rate))
        if frac > 0:
            self.delivery_bar.create_rectangle(
                0, 0, bw * frac, 6, fill=T.ACCENT_EMERALD, outline=""
            )


def main() -> None:
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    TestWindowV2(root)
    root.mainloop()


if __name__ == "__main__":
    main()
