#!/usr/bin/env python3
"""Interactive 2D Tkinter Test Window v2 for Khepera 4 Warehouse Orchestration.

Supports:
- Native integration with:
  * Default Greedy (`WarehouseSimulation`)
  * Option B SNN (`GPUWarehouseEnvOptionB` + `PopSANActor` via `sim.weights_manager`)
  * Option A Legacy SNN (`GPUWarehouseEnv` + `CaspianEONSPopulation`)
- Model / Weight selector dropdown populated from `weights/index.json` + Refresh button
- Custom Batch Order builder + Deploy button (works before start and hot-deploys live)
- Live Queue panel with hot-reorder controls (Up, Down, Boost to Top, Shuffle)
- Toggleable 5-second fading robot trajectory trails (100-tick rolling buffer at dt=0.05s)
- Play/Pause, Step, Reset, Speed slider, and live metrics (Status, Time, Deliveries,
  Collisions, Min Gap, Throughput)
"""

from __future__ import annotations

import collections
import json
import math
import os
import random
import tkinter as tk
from dataclasses import dataclass, field
from tkinter import filedialog, messagebox, ttk
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sim.batch_queue import BatchItem, BatchQueue
from sim.gpu_env import (
    GPUWarehouseEnv,
    ITEM_ASSIGNED,
    ITEM_COMPLETED,
    ITEM_INACTIVE,
    ITEM_PENDING,
    ITEM_PICKED_UP,
    STATE_IDLE,
    STATE_LOADING,
    STATE_MOVING_TO_BAY,
    STATE_MOVING_TO_STATION,
    STATE_RETURNING_TO_DOCK,
    STATE_UNLOADING,
    ScenarioSpec,
)
from sim.inventory import StorageInventory
from sim.orchestrator import RobotTaskState
from sim.simulation import WarehouseSimulation
from sim.snn_eons import CaspianEONSPopulation, EONSConfig
from sim.world_map import WorldMap

try:
    from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
except ImportError:
    GPUWarehouseEnvOptionB = None  # type: ignore[assignment,misc]

try:
    from sim.snn_mappo import PopSANActor
except ImportError:
    PopSANActor = None  # type: ignore[assignment,misc]

try:
    from sim import weights_manager
except ImportError:
    weights_manager = None  # type: ignore[assignment]


DT = 0.05
TRAIL_SECONDS = 5.0
TRAIL_MAXLEN = int(round(TRAIL_SECONDS / DT))  # 100 ticks = 5.0s
DEFAULT_WEIGHTS_INDEX = "weights/index.json"
LEGACY_OPTION_A_PATH = "best_snn_weights.pt"

ROBOT_COLORS = ["#e63946", "#2a7de1", "#2a9d8f", "#8338ec", "#f77f00", "#00b4d8"]

GREEDY_STATE_COLORS = {
    RobotTaskState.DOCKED: "#3182ce",
    RobotTaskState.IDLE: "#718096",
    RobotTaskState.RETURNING_TO_DOCK: "#805ad5",
    RobotTaskState.MOVING_TO_BAY: "#d69e2e",
    RobotTaskState.LOADING: "#dd6b20",
    RobotTaskState.MOVING_TO_STATION: "#38a169",
    RobotTaskState.WAITING_IN_LINE: "#e53e3e",
    RobotTaskState.UNLOADING: "#319795",
}

GPU_STATE_NAMES = {
    STATE_IDLE: "IDLE",
    STATE_MOVING_TO_BAY: "MOVING_TO_BAY",
    STATE_LOADING: "LOADING",
    STATE_MOVING_TO_STATION: "MOVING_TO_STATION",
    STATE_UNLOADING: "UNLOADING",
    STATE_RETURNING_TO_DOCK: "RETURNING_TO_DOCK",
}

GPU_STATE_COLORS = {
    STATE_IDLE: "#718096",
    STATE_MOVING_TO_BAY: "#d69e2e",
    STATE_LOADING: "#dd6b20",
    STATE_MOVING_TO_STATION: "#38a169",
    STATE_UNLOADING: "#319795",
    STATE_RETURNING_TO_DOCK: "#805ad5",
}

GPU_ITEM_STATUS_NAMES = {
    ITEM_INACTIVE: "INACTIVE",
    ITEM_PENDING: "PENDING",
    ITEM_ASSIGNED: "ASSIGNED",
    ITEM_PICKED_UP: "PICKED_UP",
    ITEM_COMPLETED: "COMPLETED",
}


@dataclass
class ModelEntry:
    """Selectable model/weight entry for the dropdown."""

    label: str
    backend: str  # "greedy" | "option_a" | "option_b"
    path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueueOrderEntry:
    """Unified queue item representation for UI display and hot-reordering."""

    uid: str
    batch_id: int
    item: str
    station: str
    status: str  # PENDING | ASSIGNED | PICKED_UP | COMPLETED
    assigned_robot: Optional[str] = None
    gpu_slot: Optional[int] = None
    priority: float = 10.0


@dataclass
class RobotRenderState:
    """Unified per-robot state for canvas rendering and telemetry."""

    robot_id: str
    x: float
    y: float
    theta: float
    radius: float
    state_label: str
    color: str
    ultrasonic_angles: List[float]
    ultrasonic_rays: List[float]
    us_offset_x: float
    waypoints: List[Tuple[float, float]] = field(default_factory=list)


def _blend_hex(hex_fg: str, hex_bg: str, alpha: float) -> str:
    """Blend foreground hex color with background hex color for fading trails."""
    alpha = max(0.0, min(1.0, alpha))
    r1, g1, b1 = int(hex_fg[1:3], 16), int(hex_fg[3:5], 16), int(hex_fg[5:7], 16)
    r2, g2, b2 = int(hex_bg[1:3], 16), int(hex_bg[3:5], 16), int(hex_bg[5:7], 16)
    r = int(round(r1 * alpha + r2 * (1.0 - alpha)))
    g = int(round(g1 * alpha + g2 * (1.0 - alpha)))
    b = int(round(b1 * alpha + b2 * (1.0 - alpha)))
    return f"#{r:02x}{g:02x}{b:02x}"


class SimulationController:
    """Headless-testable controller managing Greedy, Option A, and Option B backends."""

    def __init__(
        self,
        seed: int = 42,
        num_robots: int = 6,
        max_time: float = 300.0,
        dt: float = DT,
    ):
        self.seed = seed
        self.num_robots = num_robots
        self.max_time = max_time
        self.dt = dt

        self.world_map = WorldMap()
        self.inventory = StorageInventory()
        self.valid_items: List[str] = self.inventory.valid_items
        self.delivery_stations: List[str] = sorted(self.world_map.get_delivery_stations().keys())
        self.bays: Dict[str, dict] = self.world_map.get_bays()
        self.charging_docks: Dict[str, dict] = self.world_map.get_charging_docks()

        # Backend state
        self.backend_mode: str = "greedy"  # "greedy" | "option_a" | "option_b"
        self.current_model_label: str = "Default Greedy"
        self.available_models: List[ModelEntry] = []

        self.greedy_sim: Optional[WarehouseSimulation] = None
        self.gpu_env: Optional[Any] = None  # GPUWarehouseEnv or GPUWarehouseEnvOptionB
        self.option_a_pop: Optional[CaspianEONSPopulation] = None
        self.option_a_cfg: Optional[EONSConfig] = None
        self.option_b_actor: Optional[Any] = None
        self.option_b_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self.gpu_obs: Optional[torch.Tensor] = None
        self.loaded_ckpt: Optional[Dict[str, Any]] = None

        # 5-second rolling trail buffer (100 ticks at dt=0.05s)
        self.show_trail: bool = True
        self.trails: Dict[str, Deque[Tuple[float, float]]] = {}

        # Queue & metrics
        self.order_entries: List[QueueOrderEntry] = []
        self._next_batch_id: int = 1000
        self.sim_time: float = 0.0
        self.completed_deliveries: int = 0
        self.total_collisions: int = 0
        self.min_robot_gap: float = float("inf")

        self.refresh_weights()
        self.reset(mode="greedy")

    # ------------------------------------------------------------------
    # Weight / Model Discovery & Switching
    # ------------------------------------------------------------------
    def refresh_weights(self) -> List[ModelEntry]:
        """Populate model dropdown with Default Greedy, latest 3 SNN checkpoints, and legacy weights."""
        entries: List[ModelEntry] = [ModelEntry(label="Default Greedy", backend="greedy")]

        snn_entries: List[ModelEntry] = []
        if weights_manager is not None:
            try:
                raw_entries = weights_manager.load_index()
                if not isinstance(raw_entries, list) and isinstance(raw_entries, dict):
                    raw_entries = raw_entries.get("models", [])
                for item in raw_entries:
                    if not isinstance(item, dict):
                        continue
                    v = item.get("version")
                    stage = item.get("stage", "")
                    ts = item.get("timestamp", "")
                    arch = str(item.get("backend") or item.get("arch") or stage).lower()
                    backend = "option_a" if "option_a" in arch or "eons" in arch or "legacy" in arch else "option_b"
                    path = item.get("path") or item.get("checkpoint")

                    if v is not None and stage:
                        v_str = f"v{v}" if str(v).isdigit() else str(v)
                        label = f"SNN {stage} ({v_str})"
                    else:
                        label = str(item.get("label") or item.get("name") or (os.path.basename(path) if path else "Unnamed SNN"))

                    snn_entries.append(ModelEntry(label=label, backend=backend, path=path, metadata=item))
            except Exception:
                pass
        elif os.path.exists(DEFAULT_WEIGHTS_INDEX):
            try:
                with open(DEFAULT_WEIGHTS_INDEX, "r", encoding="utf-8") as f:
                    index_data = json.load(f)
                raw_entries = index_data.get("models", []) if isinstance(index_data, dict) else list(index_data)
                for item in raw_entries:
                    if not isinstance(item, dict):
                        continue
                    v = item.get("version")
                    stage = item.get("stage", "")
                    arch = str(item.get("backend") or item.get("arch") or stage).lower()
                    backend = "option_a" if "option_a" in arch or "eons" in arch or "legacy" in arch else "option_b"
                    path = item.get("path") or item.get("checkpoint")

                    if v is not None and stage:
                        v_str = f"v{v}" if str(v).isdigit() else str(v)
                        label = f"SNN {stage} ({v_str})"
                    else:
                        label = str(item.get("label") or item.get("name") or (os.path.basename(path) if path else "Unnamed SNN"))

                    snn_entries.append(ModelEntry(label=label, backend=backend, path=path, metadata=item))
            except Exception:
                pass

        # Sort snn_entries by version / timestamp descending so latest are first
        def _entry_sort_key(e: ModelEntry) -> Tuple[int, str]:
            v = e.metadata.get("version", -1) if isinstance(e.metadata, dict) else -1
            v_int = int(v) if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()) else -1
            ts = str(e.metadata.get("timestamp", "")) if isinstance(e.metadata, dict) else ""
            return (v_int, ts)

        # Separate Option B / trained models and Option A legacy
        opt_b_entries = [e for e in snn_entries if e.backend == "option_b"]
        opt_b_entries.sort(key=_entry_sort_key, reverse=True)
        # Keep latest 3 Option B checkpoints in cascade list
        entries.extend(opt_b_entries[:3])

        # Option A legacy weights
        opt_a_entries = [e for e in snn_entries if e.backend == "option_a"]
        if opt_a_entries:
            opt_a_entries.sort(key=_entry_sort_key, reverse=True)
            entries.append(opt_a_entries[0])
        elif os.path.exists(LEGACY_OPTION_A_PATH):
            entries.append(
                ModelEntry(
                    label="Option A Legacy (best_snn_weights.pt)",
                    backend="option_a",
                    path=LEGACY_OPTION_A_PATH,
                )
            )

        self.available_models = entries
        return entries

    def load_weights_file(self, filepath: str) -> str:
        """Load a custom .pt weights file from the file explorer, inspecting format to set backend."""
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(filepath, map_location=device, weights_only=False)
        if not isinstance(ckpt, dict):
            raise ValueError(f"Checkpoint in {filepath} is not a valid state dictionary.")

        # Inspect dictionary to determine whether Option A or Option B
        if "node_mask" in ckpt and "thresholds" in ckpt:
            backend = "option_a"
        elif "actor_state_dict" in ckpt or "state_dict" in ckpt or "model_state_dict" in ckpt or "config" in ckpt:
            backend = "option_b"
        else:
            raise ValueError("Unrecognized checkpoint format (neither Option A EONS nor Option B PopSAN).")

        label = f"Custom: {os.path.basename(filepath)}"
        entry = ModelEntry(label=label, backend=backend, path=filepath, metadata={"custom": True})

        # Add or update entry in available_models
        self.available_models = [m for m in self.available_models if m.label != label]
        self.available_models.append(entry)

        # Select and initialize model
        if backend == "option_a":
            required = {"node_mask", "edge_mask", "weights", "thresholds", "leak_idx"}
            missing = required - set(ckpt.keys())
            if missing:
                raise ValueError(f"Option A checkpoint missing keys: {sorted(missing)}")
            self.loaded_ckpt = ckpt
            self.current_model_label = label
            self.reset(mode="option_a")
            return f"Loaded Option A: {os.path.basename(filepath)}"
        else:
            if GPUWarehouseEnvOptionB is None or PopSANActor is None:
                raise RuntimeError("Option B modules are not available.")
            self.loaded_ckpt = ckpt
            self.current_model_label = label
            self.reset(mode="option_b")
            return f"Loaded Option B: {os.path.basename(filepath)}"

    def select_model(self, label: str) -> str:
        """Switch active backend/model by dropdown label. Returns status message."""
        match = next((m for m in self.available_models if m.label == label), None)
        if match is None:
            raise ValueError(f"Unknown model selection: {label}")

        if match.backend == "greedy":
            self.current_model_label = match.label
            self.reset(mode="greedy")
            return "Switched to Default Greedy"

        if match.backend == "option_a":
            path = match.path or LEGACY_OPTION_A_PATH
            if not os.path.exists(path):
                raise FileNotFoundError(f"Option A weights file not found: {path}")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            ckpt = torch.load(path, map_location=device, weights_only=False)
            required = {"node_mask", "edge_mask", "weights", "thresholds", "leak_idx"}
            missing = required - set(ckpt.keys())
            if missing:
                raise ValueError(f"Option A checkpoint missing keys: {sorted(missing)}")
            self.loaded_ckpt = ckpt
            self.current_model_label = match.label
            self.reset(mode="option_a")
            return f"Loaded Option A: {os.path.basename(path)}"

        # Option B SNN
        if GPUWarehouseEnvOptionB is None or PopSANActor is None or weights_manager is None:
            raise RuntimeError(
                "Option B modules (sim/gpu_env_option_b.py, sim/snn_mappo.py, sim/weights_manager.py) "
                "are not available yet."
            )
        if not match.path or not os.path.exists(match.path):
            raise FileNotFoundError(
                f"Option B checkpoint not trained/found yet: {match.path or '(no path)'}"
            )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = weights_manager.load_checkpoint(match.path, device=device)
        self.loaded_ckpt = ckpt
        self.current_model_label = match.label
        self.reset(mode="option_b")
        return f"Loaded Option B: {match.label}"

    # ------------------------------------------------------------------
    # Reset & Initialization
    # ------------------------------------------------------------------
    def reset(self, mode: Optional[str] = None, seed: Optional[int] = None) -> None:
        if mode is not None:
            self.backend_mode = mode
        if seed is not None:
            self.seed = seed

        self.sim_time = 0.0
        self.completed_deliveries = 0
        self.total_collisions = 0
        self.min_robot_gap = float("inf")
        self.order_entries.clear()
        self.trails.clear()

        if self.backend_mode == "greedy":
            self._init_greedy()
        elif self.backend_mode == "option_a":
            self._init_option_a()
        elif self.backend_mode == "option_b":
            self._init_option_b()
        else:
            raise ValueError(f"Unsupported backend mode: {self.backend_mode}")

        self._record_trails()

    def _init_greedy(self) -> None:
        self.gpu_env = None
        self.option_a_pop = None
        self.option_b_actor = None
        self.gpu_obs = None
        self.greedy_sim = WarehouseSimulation(
            world_map=self.world_map,
            inventory=StorageInventory(),
            num_docked_robots=min(4, self.num_robots),
            num_random_robots=max(0, self.num_robots - 4),
            seed=self.seed,
        )
        self._sync_orders_from_greedy()
        self._update_greedy_metrics()

    def _init_option_a(self) -> None:
        assert self.loaded_ckpt is not None
        self.greedy_sim = None
        self.option_b_actor = None

        ckpt = self.loaded_ckpt
        device = "cuda" if torch.cuda.is_available() else "cpu"
        n_robots = int(ckpt.get("num_robots", self.num_robots))
        self.num_robots = n_robots

        sc = ScenarioSpec(
            name="test_window_v2_option_a",
            seed=self.seed,
            num_batches=3,
            min_items=2,
            max_items=4,
        )
        self.option_a_cfg = EONSConfig(
            population_size=1,
            num_scenarios=1,
            num_robots=n_robots,
            n_nodes=int(ckpt.get("n_nodes", 48)),
            in_dim=int(ckpt.get("in_dim", 16)),
            out_dim=int(ckpt.get("out_dim", 4)),
        )
        self.gpu_env = GPUWarehouseEnv(
            batch_size=1,
            scenarios=[sc],
            world_map=self.world_map,
            inventory=StorageInventory(),
            num_robots=n_robots,
            max_time=self.max_time,
            us_max_range=float(ckpt.get("us_max_range_m", 0.45)),
            device=device,
        )
        if "us_ray_angles_rad" in ckpt:
            angles = torch.tensor(
                [float(a) for a in ckpt["us_ray_angles_rad"]],
                dtype=torch.float32,
                device=self.gpu_env.device,
            )
            if angles.numel() == self.gpu_env.us_angles_rel.numel():
                self.gpu_env.us_angles_rel.copy_(angles)

        self.option_a_pop = CaspianEONSPopulation(self.option_a_cfg, seed=self.seed, device=device)
        dev = self.option_a_pop.weights.device
        self.option_a_pop.node_mask[0].copy_(ckpt["node_mask"].to(dev))
        self.option_a_pop.edge_mask[0].copy_(ckpt["edge_mask"].to(dev))
        self.option_a_pop.weights[0].copy_(ckpt["weights"].to(dev))
        self.option_a_pop.thresholds[0].copy_(ckpt["thresholds"].to(dev))
        self.option_a_pop.leak_idx[0].copy_(ckpt["leak_idx"].to(dev))
        self.option_a_pop.sync_runtime_tensors()

        self.gpu_obs = self.gpu_env.reset()
        self.option_a_pop.reset_state()
        self._init_orders_from_gpu_env()
        self._update_gpu_metrics()

    def _init_option_b(self) -> None:
        assert GPUWarehouseEnvOptionB is not None and PopSANActor is not None
        assert self.loaded_ckpt is not None
        self.greedy_sim = None
        self.option_a_pop = None

        ckpt = self.loaded_ckpt
        device = "cuda" if torch.cuda.is_available() else "cpu"
        n_robots = int(ckpt.get("num_robots", self.num_robots))
        self.num_robots = n_robots

        sc = ScenarioSpec(
            name="test_window_v2_option_b",
            seed=self.seed,
            num_batches=3,
            min_items=2,
            max_items=4,
        )
        self.gpu_env = GPUWarehouseEnvOptionB(
            batch_size=1,
            scenarios=[sc],
            world_map=self.world_map,
            inventory=StorageInventory(),
            num_robots=n_robots,
            max_time=self.max_time,
            device=device,
        )
        cfg = ckpt.get("config", {})
        obs_dim = int(cfg.get("obs_dim", ckpt.get("obs_dim", self.gpu_env.OBS_DIM)))
        pop_size = int(cfg.get("pop_size", 4))
        hidden_dim = int(cfg.get("hidden_dim", 128))
        out_pop = int(cfg.get("out_pop", 8))
        substeps = int(cfg.get("substeps", 4))
        actor = PopSANActor(
            obs_dim=obs_dim,
            pop_size=pop_size,
            hidden_dim=hidden_dim,
            out_pop=out_pop,
            substeps=substeps,
            max_v=self.gpu_env.max_v,
            max_w=self.gpu_env.max_w,
        ).to(device)
        state_dict = ckpt.get("actor_state_dict") or ckpt.get("state_dict") or ckpt.get("model_state_dict")
        if state_dict is not None:
            actor.load_state_dict(state_dict)
        actor.eval()
        self.option_b_actor = actor
        self.option_b_state = actor.init_state(batch_size=n_robots, device=device)

        local_obs, _ = self.gpu_env.reset()
        self.gpu_obs = local_obs
        self._init_orders_from_gpu_env()
        self._update_gpu_metrics()

    # ------------------------------------------------------------------
    # Simulation Stepping & Trails
    # ------------------------------------------------------------------
    def step(self, dt: Optional[float] = None) -> None:
        step_dt = dt or self.dt
        if self.backend_mode == "greedy":
            assert self.greedy_sim is not None
            self.greedy_sim.step(dt=step_dt)
            self._sync_orders_from_greedy()
            self._update_greedy_metrics()
        elif self.backend_mode == "option_a":
            assert self.gpu_env is not None and self.option_a_pop is not None
            assert self.gpu_obs is not None and self.option_a_cfg is not None
            cv, cw = self.option_a_pop.act_single(
                0,
                self.gpu_obs.view(self.num_robots, self.option_a_cfg.in_dim),
                self.gpu_env.max_v,
                self.gpu_env.max_w,
            )
            self.gpu_obs = self.gpu_env.step(cv.view(1, self.num_robots), cw.view(1, self.num_robots))
            self._sync_orders_from_gpu_env()
            self._update_gpu_metrics()
        elif self.backend_mode == "option_b":
            assert self.gpu_env is not None and self.option_b_actor is not None
            assert self.gpu_obs is not None and self.option_b_state is not None
            with torch.no_grad():
                actions, _, self.option_b_state = self.option_b_actor.act(
                    self.gpu_obs.view(self.num_robots, -1),
                    self.option_b_state,
                    deterministic=True,
                )
                cmd_v = actions[:, 0].view(1, self.num_robots)
                cmd_w = actions[:, 1].view(1, self.num_robots)
            local_obs, _, _, _, _ = self.gpu_env.step(cmd_v, cmd_w)
            self.gpu_obs = local_obs
            self._sync_orders_from_gpu_env()
            self._update_gpu_metrics()

        self._record_trails()

    def is_done(self) -> bool:
        if self.backend_mode == "greedy":
            assert self.greedy_sim is not None
            return self.greedy_sim.is_done()
        assert self.gpu_env is not None
        return bool(self.gpu_env.done_mask[0].item())

    def toggle_trail(self) -> bool:
        self.show_trail = not self.show_trail
        return self.show_trail

    def _record_trails(self) -> None:
        for r in self.get_robot_render_states():
            buf = self.trails.get(r.robot_id)
            if buf is None:
                buf = collections.deque(maxlen=TRAIL_MAXLEN)
                self.trails[r.robot_id] = buf
            buf.append((r.x, r.y))

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def _update_greedy_metrics(self) -> None:
        assert self.greedy_sim is not None
        m = self.greedy_sim.get_metrics()
        self.sim_time = float(m["sim_time_s"])
        self.completed_deliveries = int(m["completed_deliveries"])
        self.total_collisions = int(m["total_collisions"])
        self.min_robot_gap = float(m["min_inter_robot_dist_m"])

    def _update_gpu_metrics(self) -> None:
        assert self.gpu_env is not None
        self.sim_time = float(self.gpu_env.sim_time[0].item())
        valid = self.gpu_env.item_valid[0]
        status = self.gpu_env.item_status[0]
        self.completed_deliveries = int(((status == ITEM_COMPLETED) & valid).sum().item())
        self.total_collisions = int(self.gpu_env.collisions[0].item())

        pos = self.gpu_env.pos[0].detach().cpu().numpy()
        for i in range(pos.shape[0]):
            for j in range(i + 1, pos.shape[0]):
                d = float(math.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
                if d < self.min_robot_gap:
                    self.min_robot_gap = d

    def get_metrics(self) -> Dict[str, Any]:
        throughput = (
            (self.completed_deliveries / (self.sim_time / 60.0))
            if self.sim_time > 1e-6
            else 0.0
        )
        return {
            "sim_time_s": self.sim_time,
            "completed_deliveries": self.completed_deliveries,
            "total_collisions": self.total_collisions,
            "min_inter_robot_dist_m": self.min_robot_gap,
            "throughput_per_min": throughput,
        }

    # ------------------------------------------------------------------
    # Hot-Deploy & Hot-Reorder Queue Operations
    # ------------------------------------------------------------------
    def deploy_batch(self, items_spec: Sequence[Tuple[str, str]]) -> int:
        """Deploy a new batch of (item, station) pairs before start or while running."""
        if not items_spec:
            raise ValueError("Batch must contain at least one item.")
        for item_name, station in items_spec:
            if item_name not in self.valid_items:
                raise ValueError(f"Invalid item '{item_name}'. Valid: {self.valid_items}")
            if station not in self.delivery_stations:
                raise ValueError(f"Invalid station '{station}'. Valid: {self.delivery_stations}")

        self._next_batch_id += 1
        batch_id = self._next_batch_id

        if self.backend_mode == "greedy":
            assert self.greedy_sim is not None
            bq = self.greedy_sim.batch_queue
            next_order = max((b.queue_order for b in bq.batches), default=0) + 1
            bq.add_batch(batch_id=batch_id, items_spec=list(items_spec), queue_order=next_order)
            self._sync_orders_from_greedy()
            return batch_id

        # GPU SNN backend (Option A or Option B)
        assert self.gpu_env is not None
        env = self.gpu_env
        if self.backend_mode == "option_b":
            before_valid = set(
                idx for idx in range(env.Q) if bool(env.item_valid[0, idx].item())
            )
            min_prio = min(
                (e.priority for e in self.order_entries if e.status == "PENDING"),
                default=10.0,
            )
            env.inject_batch(list(items_spec), priority=max(1.0, min_prio - 1.0))
            after_valid = [
                idx for idx in range(env.Q)
                if bool(env.item_valid[0, idx].item()) and idx not in before_valid
            ]
            for offset, ((item_name, station), q_idx) in enumerate(zip(items_spec, after_valid)):
                self.order_entries.append(
                    QueueOrderEntry(
                        uid=f"b{batch_id}_i{offset}",
                        batch_id=batch_id,
                        item=item_name,
                        station=station,
                        status="PENDING",
                        gpu_slot=q_idx,
                        priority=float(env.item_priority[0, q_idx].item()),
                    )
                )
            self._sync_orders_from_gpu_env()
            return batch_id

        valid_mask = env.item_valid[0].detach().cpu().numpy()
        free_slots = [idx for idx in range(env.Q) if not valid_mask[idx]]
        if len(free_slots) < len(items_spec):
            raise RuntimeError(
                f"GPU item buffer full: {len(free_slots)} free slots for {len(items_spec)} items."
            )

        min_prio = min(
            (e.priority for e in self.order_entries if e.status == "PENDING"),
            default=20.0,
        )
        cur_t = float(env.sim_time[0].item())

        for offset, (item_name, station) in enumerate(items_spec):
            q_idx = free_slots[offset]
            bays = self.inventory.find_bays_for_item(item_name)
            bay_id = bays[q_idx % len(bays)]
            bx, by = self.world_map.get_node_pos(bay_id)
            sx, sy = self.world_map.get_node_pos(station)
            prio = max(1.0, min_prio - 1.0 - offset)

            env.item_bay_pos[0, q_idx, 0] = bx
            env.item_bay_pos[0, q_idx, 1] = by
            env.item_st_pos[0, q_idx, 0] = sx
            env.item_st_pos[0, q_idx, 1] = sy
            env.item_status[0, q_idx] = ITEM_PENDING
            env.item_priority[0, q_idx] = prio
            env.item_active_t[0, q_idx] = cur_t
            env.item_deliv_t[0, q_idx] = env.max_time
            env.item_valid[0, q_idx] = True

            self.order_entries.append(
                QueueOrderEntry(
                    uid=f"b{batch_id}_i{offset}",
                    batch_id=batch_id,
                    item=item_name,
                    station=station,
                    status="PENDING",
                    gpu_slot=q_idx,
                    priority=prio,
                )
            )

        env.tpl_total_items[0] = env.item_valid[0].sum().to(torch.float32).clamp(min=1.0)
        if cur_t < env.max_time:
            env.done_mask[0] = False
        env._dispatch_tasks()
        self._sync_orders_from_gpu_env()
        return batch_id

    def reorder_pending(self, action: str, selected_uid: Optional[str] = None, rng: Optional[random.Random] = None) -> bool:
        """Hot-reorder pending items while running.

        action: 'up' | 'down' | 'top' | 'shuffle'
        Returns True if any order changed.
        """
        pending = [e for e in self.order_entries if e.status == "PENDING"]
        if len(pending) < 2:
            return False

        if action == "shuffle":
            r = rng or random.Random()
            new_pending = list(pending)
            r.shuffle(new_pending)
            # Ensure shuffle actually changes order if possible
            if new_pending == pending and len(new_pending) >= 2:
                new_pending[0], new_pending[1] = new_pending[1], new_pending[0]
        else:
            if selected_uid is None:
                return False
            idx = next((i for i, e in enumerate(pending) if e.uid == selected_uid), None)
            if idx is None:
                return False
            new_pending = list(pending)
            if action == "up":
                if idx == 0:
                    return False
                new_pending[idx - 1], new_pending[idx] = new_pending[idx], new_pending[idx - 1]
            elif action == "down":
                if idx >= len(new_pending) - 1:
                    return False
                new_pending[idx + 1], new_pending[idx] = new_pending[idx], new_pending[idx + 1]
            elif action == "top":
                if idx == 0:
                    return False
                item = new_pending.pop(idx)
                new_pending.insert(0, item)
            else:
                raise ValueError(f"Unknown reorder action: {action}")

        if self.backend_mode == "greedy":
            self._apply_pending_order_greedy(new_pending)
        else:
            self._apply_pending_order_gpu(new_pending)
        return True

    def _apply_pending_order_greedy(self, new_pending: List[QueueOrderEntry]) -> None:
        """Rewrite pending slots inside BatchQueue.batches to match new_pending order."""
        assert self.greedy_sim is not None
        bq = self.greedy_sim.batch_queue

        # Map uid -> BatchItem
        uid_to_item: Dict[str, BatchItem] = {}
        for batch in bq.batches:
            for bi in batch.items:
                uid_to_item[bi.item_uid] = bi

        ordered_items = [uid_to_item[e.uid] for e in new_pending if e.uid in uid_to_item]
        cursor = 0
        for batch in bq.batches:
            for idx, bi in enumerate(batch.items):
                if bi.status == "PENDING" and cursor < len(ordered_items):
                    batch.items[idx] = ordered_items[cursor]
                    cursor += 1

        self._sync_orders_from_greedy()

    def _apply_pending_order_gpu(self, new_pending: List[QueueOrderEntry]) -> None:
        """Assign strictly decreasing GPU priorities so _dispatch_tasks() follows new_pending."""
        assert self.gpu_env is not None
        env = self.gpu_env
        top_prio = 1000.0
        for rank, entry in enumerate(new_pending):
            prio = top_prio - 2.0 * rank
            entry.priority = prio
            if entry.gpu_slot is not None:
                env.item_priority[0, entry.gpu_slot] = prio

        non_pending = [e for e in self.order_entries if e.status != "PENDING"]
        self.order_entries = non_pending + new_pending
        self._sync_orders_from_gpu_env()

    def _sync_orders_from_greedy(self) -> None:
        assert self.greedy_sim is not None
        entries: List[QueueOrderEntry] = []
        for batch in self.greedy_sim.batch_queue.batches:
            for item in batch.items:
                entries.append(
                    QueueOrderEntry(
                        uid=item.item_uid,
                        batch_id=batch.batch_id,
                        item=item.item,
                        station=item.at_location,
                        status=item.status,
                        assigned_robot=item.assigned_robot,
                    )
                )
        self.order_entries = entries

    def _init_orders_from_gpu_env(self) -> None:
        assert self.gpu_env is not None
        env = self.gpu_env
        bay_lookup = {self.world_map.get_node_pos(bid): bdata.get("material", bid) for bid, bdata in self.bays.items()}
        st_lookup = {self.world_map.get_node_pos(sid): sid for sid in self.delivery_stations}

        valid = env.item_valid[0].detach().cpu().numpy()
        statuses = env.item_status[0].detach().cpu().numpy()
        prios = env.item_priority[0].detach().cpu().numpy()
        bay_pos = env.item_bay_pos[0].detach().cpu().numpy()
        st_pos = env.item_st_pos[0].detach().cpu().numpy()

        entries: List[QueueOrderEntry] = []
        for q in range(env.Q):
            if not valid[q]:
                continue
            bx, by = float(bay_pos[q, 0]), float(bay_pos[q, 1])
            sx, sy = float(st_pos[q, 0]), float(st_pos[q, 1])
            item_name = min(bay_lookup.items(), key=lambda kv: math.hypot(kv[0][0] - bx, kv[0][1] - by))[1]
            st_name = min(st_lookup.items(), key=lambda kv: math.hypot(kv[0][0] - sx, kv[0][1] - sy))[1]
            entries.append(
                QueueOrderEntry(
                    uid=f"gpu_q{q}",
                    batch_id=1,
                    item=str(item_name),
                    station=str(st_name),
                    status=GPU_ITEM_STATUS_NAMES.get(int(statuses[q]), "PENDING"),
                    gpu_slot=q,
                    priority=float(prios[q]),
                )
            )
        # Sort pending by descending priority so UI matches dispatch order
        non_pending = [e for e in entries if e.status != "PENDING"]
        pending = sorted([e for e in entries if e.status == "PENDING"], key=lambda e: -e.priority)
        self.order_entries = non_pending + pending

    def _sync_orders_from_gpu_env(self) -> None:
        assert self.gpu_env is not None
        env = self.gpu_env
        statuses = env.item_status[0].detach().cpu().numpy()
        prios = env.item_priority[0].detach().cpu().numpy()

        slot_to_robot: Dict[int, str] = {}
        if self.backend_mode == "option_b":
            carrying_items = env.carrying_item_idx[0].detach().cpu().numpy()
            for r in range(self.num_robots):
                c_item = int(carrying_items[r])
                if c_item >= 0:
                    slot_to_robot[c_item] = f"R{r}"
        else:
            robot_items = env.robot_item[0].detach().cpu().numpy()
            robot_states = env.robot_state[0].detach().cpu().numpy()
            for r in range(self.num_robots):
                if int(robot_states[r]) in (STATE_MOVING_TO_BAY, STATE_LOADING, STATE_MOVING_TO_STATION, STATE_UNLOADING):
                    slot_to_robot[int(robot_items[r])] = f"R{r}"

        for entry in self.order_entries:
            if entry.gpu_slot is not None:
                q = entry.gpu_slot
                entry.status = GPU_ITEM_STATUS_NAMES.get(int(statuses[q]), entry.status)
                entry.priority = float(prios[q])
                entry.assigned_robot = slot_to_robot.get(q)

        non_pending = [e for e in self.order_entries if e.status != "PENDING"]
        pending = sorted([e for e in self.order_entries if e.status == "PENDING"], key=lambda e: -e.priority)
        self.order_entries = non_pending + pending

    # ------------------------------------------------------------------
    # Rendering Data
    # ------------------------------------------------------------------
    def get_robot_render_states(self) -> List[RobotRenderState]:
        states: List[RobotRenderState] = []
        if self.backend_mode == "greedy":
            assert self.greedy_sim is not None
            for idx, (rid, robot) in enumerate(self.greedy_sim.robots.items()):
                a = self.greedy_sim.orchestrator.assignments[rid]
                us = robot.last_ultrasonic
                angles = list(us.angles_rel) if us else []
                rays = list(us.rays) if us else []
                states.append(
                    RobotRenderState(
                        robot_id=rid,
                        x=robot.x,
                        y=robot.y,
                        theta=robot.theta,
                        radius=robot.radius,
                        state_label=a.state.value,
                        color=GREEDY_STATE_COLORS.get(a.state, ROBOT_COLORS[idx % len(ROBOT_COLORS)]),
                        ultrasonic_angles=angles,
                        ultrasonic_rays=rays,
                        us_offset_x=robot.us_offset_x,
                        waypoints=list(a.waypoints),
                    )
                )
            return states

        assert self.gpu_env is not None
        env = self.gpu_env
        pos = env.pos[0].detach().cpu().numpy()
        theta = env.theta[0].detach().cpu().numpy()
        rays = env.us_rays_buf[0].detach().cpu().numpy()
        angles = env.us_angles_rel.detach().cpu().numpy().tolist()

        if self.backend_mode == "option_b":
            carrying_stations = env.carrying_station_id[0].detach().cpu().numpy()
            dwelling_types = env.robot_dwelling_type[0].detach().cpu().numpy()
            station_pos = env.station_pos.detach().cpu().numpy()

            for r in range(self.num_robots):
                c_st = int(carrying_stations[r])
                dwell = int(dwelling_types[r])
                if dwell == 1:  # DWELL_LOADING
                    st_code = STATE_LOADING
                    st_label = "LOADING"
                    wps = []
                elif dwell == 2:  # DWELL_UNLOADING
                    st_code = STATE_UNLOADING
                    st_label = "UNLOADING"
                    wps = []
                elif c_st >= 0:
                    st_code = STATE_MOVING_TO_STATION
                    st_label = "MOVING_TO_STATION"
                    wps = [(float(station_pos[c_st, 0]), float(station_pos[c_st, 1]))]
                else:
                    st_code = STATE_IDLE
                    st_label = "IDLE / SEEKING"
                    wps = []

                states.append(
                    RobotRenderState(
                        robot_id=f"khepera_{r}",
                        x=float(pos[r, 0]),
                        y=float(pos[r, 1]),
                        theta=float(theta[r]),
                        radius=float(env.radius),
                        state_label=st_label,
                        color=GPU_STATE_COLORS.get(st_code, ROBOT_COLORS[r % len(ROBOT_COLORS)]),
                        ultrasonic_angles=angles,
                        ultrasonic_rays=[float(v) for v in rays[r]],
                        us_offset_x=float(env.us_offset_x),
                        waypoints=wps,
                    )
                )
            return states

        r_states = env.robot_state[0].detach().cpu().numpy()
        r_goals = env.robot_goal[0].detach().cpu().numpy()

        for r in range(self.num_robots):
            st_code = int(r_states[r])
            wps = [(float(r_goals[r, 0]), float(r_goals[r, 1]))] if st_code != STATE_IDLE else []
            states.append(
                RobotRenderState(
                    robot_id=f"khepera_{r}",
                    x=float(pos[r, 0]),
                    y=float(pos[r, 1]),
                    theta=float(theta[r]),
                    radius=float(env.radius),
                    state_label=GPU_STATE_NAMES.get(st_code, str(st_code)),
                    color=GPU_STATE_COLORS.get(st_code, ROBOT_COLORS[r % len(ROBOT_COLORS)]),
                    ultrasonic_angles=angles,
                    ultrasonic_rays=[float(v) for v in rays[r]],
                    us_offset_x=float(env.us_offset_x),
                    waypoints=wps,
                )
            )
        return states


class TestWindowV2:
    """Interactive Tkinter 2D Viewer & Control Panel."""

    CANVAS_BG = "#f7fafc"

    def __init__(self, controller: Optional[SimulationController] = None, scale: float = 105.0):
        self.ctrl = controller or SimulationController()
        self.scale = scale
        self.running = False
        self.speed_mult = 2.0
        self.draft_items: List[Tuple[str, str]] = []

        self.root = tk.Tk()
        self.root.title("Khepera 4 Swarm — Interactive Test Window v2")
        self.root.configure(bg="#1a202c")

        w_px = int(self.ctrl.world_map.width_m * self.scale)
        h_px = int(self.ctrl.world_map.height_m * self.scale)

        main_frame = tk.Frame(self.root, bg="#1a202c")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Left: 2D Map Canvas
        self.canvas = tk.Canvas(
            main_frame,
            width=w_px,
            height=h_px,
            bg=self.CANVAS_BG,
            highlightthickness=1,
            highlightbackground="#4a5568",
        )
        self.canvas.pack(side=tk.LEFT, padx=(0, 8))

        # Right: Controls & Telemetry
        panel = tk.Frame(main_frame, width=420, bg="#2d3748")
        panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        panel.pack_propagate(False)

        self._build_panel(panel)
        self._draw_static_map()
        self._redraw_dynamic()

    def _to_px(self, x: float, y: float) -> Tuple[float, float]:
        h_px = self.ctrl.world_map.height_m * self.scale
        return (x * self.scale, h_px - y * self.scale)

    def _build_panel(self, panel: tk.Frame) -> None:
        # 1. Model / Weight Selector
        model_frame = tk.LabelFrame(
            panel, text="Model / Weight Selector", bg="#2d3748", fg="#f7fafc", font=("Sans", 9, "bold")
        )
        model_frame.pack(fill=tk.X, padx=8, pady=(8, 4))

        self.model_var = tk.StringVar(value=self.ctrl.current_model_label)
        self.model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_var,
            values=[m.label for m in self.ctrl.available_models],
            state="readonly",
        )
        self.model_combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 4), pady=6)
        self.model_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_select_model())

        tk.Button(
            model_frame,
            text="Browse...",
            command=self._on_browse_weights,
            bg="#3182ce",
            fg="white",
            relief=tk.FLAT,
        ).pack(side=tk.LEFT, padx=(0, 4), pady=6)

        tk.Button(
            model_frame,
            text="Refresh",
            command=self._on_refresh_weights,
            bg="#4a5568",
            fg="white",
            relief=tk.FLAT,
        ).pack(side=tk.RIGHT, padx=(0, 6), pady=6)

        # 2. Playback & Trail Controls
        ctrl = tk.Frame(panel, bg="#2d3748")
        ctrl.pack(fill=tk.X, padx=8, pady=4)

        self.play_btn = tk.Button(
            ctrl, text="Play", width=7, command=self._toggle_play, bg="#3182ce", fg="white", relief=tk.FLAT
        )
        self.play_btn.pack(side=tk.LEFT, padx=2)

        tk.Button(
            ctrl, text="Step", width=6, command=self._step_once, bg="#4a5568", fg="white", relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=2)

        tk.Button(
            ctrl, text="Reset", width=6, command=self._reset_sim, bg="#38a169", fg="white", relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=2)

        self.trail_btn = tk.Button(
            ctrl,
            text="Show 5s Trail: ON",
            width=16,
            command=self._toggle_trail,
            bg="#805ad5",
            fg="white",
            relief=tk.FLAT,
        )
        self.trail_btn.pack(side=tk.RIGHT, padx=2)

        # Speed slider
        spd_frame = tk.Frame(panel, bg="#2d3748")
        spd_frame.pack(fill=tk.X, padx=8, pady=2)
        tk.Label(spd_frame, text="Speed:", bg="#2d3748", fg="#e2e8f0", font=("Sans", 9)).pack(side=tk.LEFT)
        self.speed_var = tk.DoubleVar(value=self.speed_mult)
        tk.Scale(
            spd_frame,
            from_=0.5,
            to=8.0,
            resolution=0.5,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            bg="#2d3748",
            fg="#e2e8f0",
            highlightthickness=0,
            troughcolor="#1a202c",
            command=lambda v: setattr(self, "speed_mult", float(v)),
        ).pack(side=tk.LEFT, fill=tk.X, expand=True)

        # 3. Live Metrics
        self.metrics_lbl = tk.Label(
            panel,
            text="",
            justify=tk.LEFT,
            anchor="w",
            bg="#1a202c",
            fg="#90cdf4",
            font=("Monospace", 9),
            padx=8,
            pady=6,
        )
        self.metrics_lbl.pack(fill=tk.X, padx=8, pady=4)

        # 4. Create Batch Order Panel
        order_frame = tk.LabelFrame(
            panel, text="Create Batch Order", bg="#2d3748", fg="#f7fafc", font=("Sans", 9, "bold")
        )
        order_frame.pack(fill=tk.X, padx=8, pady=4)

        row1 = tk.Frame(order_frame, bg="#2d3748")
        row1.pack(fill=tk.X, padx=6, pady=4)

        self.item_var = tk.StringVar(value=self.ctrl.valid_items[0])
        ttk.Combobox(
            row1, textvariable=self.item_var, values=self.ctrl.valid_items, state="readonly", width=10
        ).pack(side=tk.LEFT, padx=(0, 4))

        self.station_var = tk.StringVar(value=self.ctrl.delivery_stations[0])
        ttk.Combobox(
            row1, textvariable=self.station_var, values=self.ctrl.delivery_stations, state="readonly", width=14
        ).pack(side=tk.LEFT, padx=(0, 4))

        self.qty_var = tk.IntVar(value=1)
        tk.Spinbox(row1, from_=1, to=10, textvariable=self.qty_var, width=4).pack(side=tk.LEFT, padx=(0, 4))

        tk.Button(
            row1, text="+Add", command=self._add_draft_item, bg="#4a5568", fg="white", relief=tk.FLAT
        ).pack(side=tk.LEFT, padx=2)

        row2 = tk.Frame(order_frame, bg="#2d3748")
        row2.pack(fill=tk.X, padx=6, pady=(0, 6))

        self.draft_lbl = tk.Label(
            row2, text="Draft: (empty — deploys selected qty)", bg="#2d3748", fg="#cbd5e0", font=("Sans", 8)
        )
        self.draft_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Button(
            row2, text="Clear", command=self._clear_draft, bg="#718096", fg="white", relief=tk.FLAT
        ).pack(side=tk.RIGHT, padx=(4, 0))

        tk.Button(
            row2,
            text="Deploy Batch",
            command=self._deploy_batch,
            bg="#dd6b20",
            fg="white",
            font=("Sans", 9, "bold"),
            relief=tk.FLAT,
        ).pack(side=tk.RIGHT)

        # 5. Live Queue Panel with Hot-Reorder Controls
        queue_frame = tk.LabelFrame(
            panel, text="Live Queue (Hot-Reorder)", bg="#2d3748", fg="#f7fafc", font=("Sans", 9, "bold")
        )
        queue_frame.pack(fill=tk.BOTH, expand=True, padx=8, pady=(4, 8))

        self.queue_listbox = tk.Listbox(
            queue_frame,
            bg="#1a202c",
            fg="#e2e8f0",
            selectbackground="#3182ce",
            font=("Monospace", 8),
            relief=tk.FLAT,
            exportselection=False,
        )
        self.queue_listbox.pack(fill=tk.BOTH, expand=True, padx=6, pady=(6, 4))

        qbtn = tk.Frame(queue_frame, bg="#2d3748")
        qbtn.pack(fill=tk.X, padx=6, pady=(0, 6))

        for label, act in (
            ("Up", "up"),
            ("Down", "down"),
            ("Boost to Top", "top"),
            ("Shuffle", "shuffle"),
        ):
            tk.Button(
                qbtn,
                text=label,
                command=lambda a=act: self._reorder_queue(a),
                bg="#4a5568",
                fg="white",
                relief=tk.FLAT,
            ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    def _draw_static_map(self) -> None:
        self.canvas.delete("static")
        wm = self.ctrl.world_map

        for u, v in wm.edges:
            nu, nv = wm.nodes[u], wm.nodes[v]
            if nu.get("spur") or nv.get("spur"):
                continue
            x1, y1 = self._to_px(*nu["pos"])
            x2, y2 = self._to_px(*nv["pos"])
            self.canvas.create_line(
                x1, y1, x2, y2, fill="#cbd5e0", width=1.5, arrow=tk.LAST, arrowshape=(6, 8, 3), tags="static"
            )

        for obs in wm.obstacles:
            x1, y1 = self._to_px(obs.min_x, obs.max_y)
            x2, y2 = self._to_px(obs.max_x, obs.min_y)
            self.canvas.create_rectangle(x1, y1, x2, y2, fill="#2d3748", outline="#1a202c", tags="static")

        for bay_id, data in wm.get_bays().items():
            bx, by = self._to_px(*data["pos"])
            self.canvas.create_rectangle(bx - 9, by - 9, bx + 9, by + 9, fill="#ecc94b", outline="black", tags="static")
            self.canvas.create_text(
                bx, by - 16, text=data.get("material", bay_id), font=("Sans", 7, "bold"), fill="#2d3748", tags="static"
            )

        for st_id, data in wm.get_delivery_stations().items():
            sx, sy = self._to_px(*data["pos"])
            self.canvas.create_polygon(
                sx, sy - 10, sx + 10, sy, sx, sy + 10, sx - 10, sy, fill="#48bb78", outline="black", tags="static"
            )
            self.canvas.create_text(sx, sy + 18, text=st_id, font=("Sans", 7, "bold"), fill="#22543d", tags="static")

        for d_id, data in wm.get_charging_docks().items():
            dx, dy = self._to_px(*data["pos"])
            self.canvas.create_polygon(
                dx, dy - 8, dx + 8, dy + 6, dx - 8, dy + 6, fill="#63b3ed", outline="black", tags="static"
            )
            self.canvas.create_text(dx + 22, dy, text=d_id, font=("Sans", 7), fill="#2a4365", tags="static")

    def _draw_fading_trails(self, robots: List[RobotRenderState]) -> None:
        if not self.ctrl.show_trail:
            return
        n_buckets = 8
        for idx, r in enumerate(robots):
            pts = list(self.ctrl.trails.get(r.robot_id, ()))
            if len(pts) < 2:
                continue
            base_color = ROBOT_COLORS[idx % len(ROBOT_COLORS)]
            bucket_size = max(1, len(pts) // n_buckets)
            for start in range(0, len(pts) - 1, bucket_size):
                end = min(len(pts), start + bucket_size + 1)
                seg = pts[start:end]
                if len(seg) < 2:
                    continue
                alpha = 0.15 + 0.85 * (end / len(pts))
                color = _blend_hex(base_color, self.CANVAS_BG, alpha)
                coords: List[float] = []
                for px_m, py_m in seg:
                    cx, cy = self._to_px(px_m, py_m)
                    coords.extend([cx, cy])
                self.canvas.create_line(*coords, fill=color, width=2.0, tags="dynamic")

    def _redraw_dynamic(self) -> None:
        self.canvas.delete("dynamic")
        robots = self.ctrl.get_robot_render_states()

        self._draw_fading_trails(robots)

        for r in robots:
            rx, ry = self._to_px(r.x, r.y)
            r_px = r.radius * self.scale

            if r.waypoints:
                pts = [rx, ry]
                for wx, wy in r.waypoints:
                    px, py = self._to_px(wx, wy)
                    pts.extend([px, py])
                self.canvas.create_line(*pts, fill=r.color, dash=(3, 3), width=1.2, tags="dynamic")

            if r.ultrasonic_angles and r.ultrasonic_rays:
                sx = r.x + r.us_offset_x * math.cos(r.theta)
                sy = r.y + r.us_offset_x * math.sin(r.theta)
                spx, spy = self._to_px(sx, sy)
                for rel, dist in zip(r.ultrasonic_angles, r.ultrasonic_rays):
                    ang = r.theta + rel
                    ex, ey = self._to_px(
                        sx + min(dist, 0.9) * math.cos(ang),
                        sy + min(dist, 0.9) * math.sin(ang),
                    )
                    self.canvas.create_line(spx, spy, ex, ey, fill="#ed8936", width=1, tags="dynamic")

            self.canvas.create_oval(
                rx - r_px, ry - r_px, rx + r_px, ry + r_px, fill=r.color, outline="black", width=1.5, tags="dynamic"
            )
            hx, hy = self._to_px(
                r.x + r.radius * math.cos(r.theta),
                r.y + r.radius * math.sin(r.theta),
            )
            self.canvas.create_line(rx, ry, hx, hy, fill="white", width=2, tags="dynamic")
            self.canvas.create_text(
                rx,
                ry - r_px - 7,
                text=r.robot_id.replace("khepera_", "R"),
                font=("Sans", 7, "bold"),
                fill="#1a202c",
                tags="dynamic",
            )

        self._update_panel_text()

    def _update_panel_text(self) -> None:
        m = self.ctrl.get_metrics()
        status = "DONE" if self.ctrl.is_done() else ("RUNNING" if self.running else "PAUSED")
        gap_str = f"{m['min_inter_robot_dist_m']:.3f}m" if math.isfinite(m["min_inter_robot_dist_m"]) else "--"
        self.metrics_lbl.config(
            text=(
                f"Status: {status:<8}  Time: {m['sim_time_s']:.1f}s\n"
                f"Deliveries: {m['completed_deliveries']:<4}  Collisions: {m['total_collisions']}\n"
                f"Min Gap: {gap_str:<8}  Throughput: {m['throughput_per_min']:.2f}/min"
            )
        )

        # Preserve selection by uid across refresh
        selected_uid = self._get_selected_queue_uid()
        self.queue_listbox.delete(0, tk.END)
        new_sel_idx: Optional[int] = None
        for idx, entry in enumerate(self.ctrl.order_entries):
            who = f" [{entry.assigned_robot}]" if entry.assigned_robot else ""
            self.queue_listbox.insert(
                tk.END,
                f"B#{entry.batch_id:<4} {entry.item:<8} -> {entry.station:<14} [{entry.status}{who}]",
            )
            if entry.uid == selected_uid:
                new_sel_idx = idx
        if new_sel_idx is not None:
            self.queue_listbox.selection_set(new_sel_idx)

    def _get_selected_queue_uid(self) -> Optional[str]:
        sel = self.queue_listbox.curselection()
        if not sel:
            return None
        idx = int(sel[0])
        if 0 <= idx < len(self.ctrl.order_entries):
            return self.ctrl.order_entries[idx].uid
        return None

    # ------------------------------------------------------------------
    # UI Callbacks
    # ------------------------------------------------------------------
    def _on_refresh_weights(self) -> None:
        entries = self.ctrl.refresh_weights()
        self.model_combo["values"] = [m.label for m in entries]
        if self.ctrl.current_model_label not in [m.label for m in entries]:
            self.model_var.set("Default Greedy")

    def _on_browse_weights(self) -> None:
        initial_dir = os.path.join(os.getcwd(), "weights") if os.path.exists("weights") else os.getcwd()
        path = filedialog.askopenfilename(
            title="Select SNN Weights (.pt)",
            initialdir=initial_dir,
            filetypes=[("PyTorch Weights", "*.pt *.pth"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            msg = self.ctrl.load_weights_file(path)
            self.model_combo["values"] = [m.label for m in self.ctrl.available_models]
            self.model_var.set(self.ctrl.current_model_label)
            self.running = False
            self.play_btn.config(text="Play")
            self._redraw_dynamic()
        except Exception as exc:
            self.model_var.set(self.ctrl.current_model_label)
            messagebox.showerror("Model Load Error", str(exc))

    def _on_select_model(self) -> None:
        label = self.model_var.get()
        try:
            self.ctrl.select_model(label)
            self.running = False
            self.play_btn.config(text="Play")
            self._redraw_dynamic()
        except Exception as exc:
            self.model_var.set(self.ctrl.current_model_label)
            messagebox.showerror("Model Load Error", str(exc))

    def _toggle_play(self) -> None:
        self.running = not self.running
        self.play_btn.config(text="Pause" if self.running else "Play")

    def _step_once(self) -> None:
        self.running = False
        self.play_btn.config(text="Play")
        self.ctrl.step()
        self._redraw_dynamic()

    def _reset_sim(self) -> None:
        self.ctrl.reset(seed=self.ctrl.seed + 1)
        self.running = False
        self.play_btn.config(text="Play")
        self._redraw_dynamic()

    def _toggle_trail(self) -> None:
        on = self.ctrl.toggle_trail()
        self.trail_btn.config(text=f"Show 5s Trail: {'ON' if on else 'OFF'}")
        self._redraw_dynamic()

    def _add_draft_item(self) -> None:
        qty = max(1, int(self.qty_var.get()))
        item = self.item_var.get()
        station = self.station_var.get()
        for _ in range(qty):
            self.draft_items.append((item, station))
        self.draft_lbl.config(text=f"Draft: {len(self.draft_items)} item(s) staged")

    def _clear_draft(self) -> None:
        self.draft_items.clear()
        self.draft_lbl.config(text="Draft: (empty — deploys selected qty)")

    def _deploy_batch(self) -> None:
        if self.draft_items:
            spec = list(self.draft_items)
            self._clear_draft()
        else:
            qty = max(1, int(self.qty_var.get()))
            spec = [(self.item_var.get(), self.station_var.get()) for _ in range(qty)]
        try:
            self.ctrl.deploy_batch(spec)
            self._redraw_dynamic()
        except Exception as exc:
            messagebox.showerror("Deploy Error", str(exc))

    def _reorder_queue(self, action: str) -> None:
        uid = self._get_selected_queue_uid()
        if self.ctrl.reorder_pending(action, selected_uid=uid):
            self._redraw_dynamic()

    def _tick(self) -> None:
        if self.running and not self.ctrl.is_done():
            steps = max(1, int(round(self.speed_mult)))
            for _ in range(steps):
                if not self.ctrl.is_done():
                    self.ctrl.step()
            self._redraw_dynamic()
        elif self.ctrl.is_done():
            self._redraw_dynamic()
        self.root.after(33, self._tick)

    def run(self) -> None:
        self.root.after(33, self._tick)
        self.root.mainloop()


if __name__ == "__main__":
    TestWindowV2().run()
