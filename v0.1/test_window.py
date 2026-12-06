#!/usr/bin/env python3
"""Interactive 2D Tkinter Test Window for Khepera 4 Warehouse Orchestration.

Supports:
- Switching between Default Greedy (WarehouseSimulation) and Trained SNN (best_snn_weights.pt)
- Creating custom batch orders and deploying / hot-deploying them while running
- Live hot-reordering (Move Up, Move Down, Boost to Top, Shuffle) of pending orders at runtime
- Toggleable ~5-second fading robot trajectory trails
"""

from __future__ import annotations

import collections
import math
import os
import random
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from sim import WarehouseSimulation
from sim.gpu_env import GPUWarehouseEnv, ScenarioSpec
from sim.snn_eons import CaspianEONSPopulation, EONSConfig
from sim.world_map import WorldMap


DEFAULT_WEIGHTS_PATH = "best_snn_weights.pt"
DT = 0.05
TRAIL_SECONDS = 5.0
TRAIL_MAXLEN = int(round(TRAIL_SECONDS / DT))  # 100 ticks = 5.0 seconds
ROBOT_COLORS = ["#e63946", "#2a7de1", "#2a9d8f", "#8338ec", "#f77f00", "#00b4d8"]
DEFAULT_BAYS = ["oriental", "casing", "bay_3", "bay_4", "bay_5"]
DEFAULT_STATIONS = ["primary_line_1", "primary_line_2"]


def _discover_map_names(wmap: Any) -> Tuple[List[str], List[str]]:
    """Extract bay and station names from WorldMap with safe fallbacks."""
    bays: List[str] = []
    stations: List[str] = []

    for attr in ("bays", "bay_nodes", "pickup_bays", "loading_bays"):
        val = getattr(wmap, attr, None)
        if isinstance(val, dict) and val:
            bays = list(val.keys())
            break
        if isinstance(val, (list, tuple)) and val:
            bays = [getattr(x, "name", getattr(x, "id", str(x))) for x in val]
            break

    for attr in ("stations", "station_nodes", "delivery_stations", "unloading_stations"):
        val = getattr(wmap, attr, None)
        if isinstance(val, dict) and val:
            stations = list(val.keys())
            break
        if isinstance(val, (list, tuple)) and val:
            stations = [getattr(x, "name", getattr(x, "id", str(x))) for x in val]
            break

    return (bays or list(DEFAULT_BAYS)), (stations or list(DEFAULT_STATIONS))


def _apply_ray_angles(env_obj: Any, angles: List[float]) -> None:
    """Apply saved ultrasonic ray angles onto GPUWarehouseEnv if the buffer exists."""
    wide_t = torch.tensor(angles, device=env_obj.pos.device, dtype=torch.float32)
    for attr in ("us_ray_angles", "ray_angles", "sensor_angles", "us_angles", "ray_offsets"):
        if hasattr(env_obj, attr):
            val = getattr(env_obj, attr)
            if isinstance(val, torch.Tensor) and val.numel() == len(angles):
                val.copy_(wide_t.view_as(val))
                return


class SimulationBackend:
    """Unified runtime wrapper for Greedy (WarehouseSimulation) and Trained SNN (GPUWarehouseEnv)."""

    def __init__(self, seed: int = 42, num_robots: int = 6, max_time: float = 300.0):
        self.seed = seed
        self.num_robots = num_robots
        self.max_time = max_time
        self.mode: str = "greedy"  # "greedy" | "snn"
        self.weights_path: Optional[str] = None
        self.checkpoint: Optional[Dict[str, Any]] = None

        self.wmap = WorldMap()
        self.bay_names, self.station_names = _discover_map_names(self.wmap)

        # Greedy backend
        self.greedy_sim: Optional[WarehouseSimulation] = None

        # SNN backend
        self.snn_env: Optional[GPUWarehouseEnv] = None
        self.snn_pop: Optional[CaspianEONSPopulation] = None
        self.snn_obs: Optional[torch.Tensor] = None
        self.snn_cfg: Optional[EONSConfig] = None
        self.us_max_range: float = 0.45
        self.ray_angles: List[float] = [-math.pi / 2, -math.pi / 4, 0.0, math.pi / 4, math.pi / 2]

        # Unified mirrored order book for UI display & hot-deploy/reorder
        # Each entry: {"id": int, "batch": int, "bay": str, "station": str, "priority": int, "status": str, "slot": int}
        self.order_book: List[Dict[str, Any]] = []
        self._next_order_id = 1
        self._next_batch_id = 1

        self.sim_time: float = 0.0
        self.delivered_count: int = 0
        self.collision_count: int = 0

        self.reset(mode="greedy")

    def load_weights(self, path: str) -> str:
        """Load trained SNN weights (.pt) exported by snn_option_a_v3.ipynb."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Weights file not found: {path}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ckpt = torch.load(path, map_location=device, weights_only=False)
        required = {"node_mask", "edge_mask", "weights", "thresholds", "leak_idx"}
        missing = required - set(ckpt.keys())
        if missing:
            raise ValueError(f"Checkpoint missing required keys: {sorted(missing)}")

        self.checkpoint = ckpt
        self.weights_path = path
        self.us_max_range = float(ckpt.get("us_max_range_m", 0.45))
        if "us_ray_angles_rad" in ckpt:
            self.ray_angles = [float(a) for a in ckpt["us_ray_angles_rad"]]
        self.num_robots = int(ckpt.get("num_robots", self.num_robots))

        best_fit = ckpt.get("best_fitness", float("nan"))
        ep = ckpt.get("epoch", "?")
        nodes = int(ckpt["node_mask"].sum().item())
        edges = int(ckpt["edge_mask"].sum().item())
        return f"Loaded {os.path.basename(path)} | fit={best_fit:.3f} | ep={ep} | N+E={nodes}+{edges}"

    def reset(self, mode: Optional[str] = None, seed: Optional[int] = None) -> None:
        if mode is not None:
            self.mode = mode
        if seed is not None:
            self.seed = seed

        self.sim_time = 0.0
        self.delivered_count = 0
        self.collision_count = 0
        self.order_book.clear()
        self._next_order_id = 1
        self._next_batch_id = 1

        if self.mode == "snn":
            if self.checkpoint is None:
                raise RuntimeError("Load a trained weights (.pt) file before switching to SNN mode.")
            self._init_snn()
        else:
            self._init_greedy()

    def _init_greedy(self) -> None:
        self.greedy_sim = WarehouseSimulation(
            num_docked_robots=min(4, self.num_robots),
            num_random_robots=max(0, self.num_robots - 4),
            seed=self.seed,
        )
        self._sync_order_book_from_greedy()

    def _init_snn(self) -> None:
        assert self.checkpoint is not None
        ckpt = self.checkpoint
        sc = ScenarioSpec(
            name="live_test_window",
            seed=self.seed,
            num_batches=3,
            min_items=2,
            max_items=4,
        )
        self.snn_cfg = EONSConfig(
            population_size=1,
            num_scenarios=1,
            num_robots=self.num_robots,
            n_nodes=int(ckpt.get("n_nodes", 48)),
            in_dim=int(ckpt.get("in_dim", 16)),
            out_dim=int(ckpt.get("out_dim", 4)),
        )
        self.snn_env = GPUWarehouseEnv(
            batch_size=1,
            scenarios=[sc],
            num_robots=self.num_robots,
            max_time=self.max_time,
            us_max_range=self.us_max_range,
        )
        _apply_ray_angles(self.snn_env, self.ray_angles)

        self.snn_pop = CaspianEONSPopulation(self.snn_cfg, seed=self.seed)
        dev = self.snn_pop.weights.device
        self.snn_pop.node_mask[0].copy_(ckpt["node_mask"].to(dev))
        self.snn_pop.edge_mask[0].copy_(ckpt["edge_mask"].to(dev))
        self.snn_pop.weights[0].copy_(ckpt["weights"].to(dev))
        self.snn_pop.thresholds[0].copy_(ckpt["thresholds"].to(dev))
        self.snn_pop.leak_idx[0].copy_(ckpt["leak_idx"].to(dev))
        self.snn_pop.sync_runtime_tensors()

        self.snn_obs = self.snn_env.reset()
        self.snn_pop.reset_state()
        self._sync_order_book_from_snn()

    def step(self, dt: float = DT) -> None:
        if self.mode == "greedy":
            assert self.greedy_sim is not None
            if hasattr(self.greedy_sim, "step"):
                self.greedy_sim.step(dt)
            elif hasattr(self.greedy_sim, "tick"):
                self.greedy_sim.tick(dt)
            self.sim_time = float(getattr(self.greedy_sim, "time", getattr(self.greedy_sim, "sim_time", self.sim_time + dt)))
            self._sync_order_book_from_greedy()
            self.collision_count = int(getattr(self.greedy_sim, "total_collisions", getattr(self.greedy_sim, "collisions", 0)))
        else:
            assert self.snn_env is not None and self.snn_pop is not None and self.snn_obs is not None and self.snn_cfg is not None
            cv, cw = self.snn_pop.act_single(
                0,
                self.snn_obs.view(self.num_robots, self.snn_cfg.in_dim),
                self.snn_env.max_v,
                self.snn_env.max_w,
            )
            self.snn_obs = self.snn_env.step(cv.view(1, self.num_robots), cw.view(1, self.num_robots))
            self.sim_time = float(self.snn_env.sim_time[0].item())
            self.collision_count = int(self.snn_env.collisions[0].item())
            self._sync_order_book_from_snn()

    def get_robot_states(self) -> List[Tuple[float, float, float, List[float]]]:
        """Return list of (x, y, theta, ultrasonic_rays[5]) for each robot."""
        states: List[Tuple[float, float, float, List[float]]] = []
        if self.mode == "greedy" and self.greedy_sim is not None:
            robots = self.greedy_sim.robots
            iterable = robots.values() if isinstance(robots, dict) else robots
            for r in iterable:
                rays = list(getattr(r, "ultrasonic_rays", [self.us_max_range] * 5))
                if len(rays) < 5:
                    rays = rays + [self.us_max_range] * (5 - len(rays))
                states.append((float(r.x), float(r.y), float(getattr(r, "theta", 0.0)), [float(x) for x in rays[:5]]))
        elif self.mode == "snn" and self.snn_env is not None:
            pos = self.snn_env.pos[0].detach().cpu().numpy()
            th = self.snn_env.theta[0].detach().cpu().numpy()
            rays_buf = self.snn_env.us_rays_buf[0].detach().cpu().numpy()
            for i in range(pos.shape[0]):
                states.append((float(pos[i, 0]), float(pos[i, 1]), float(th[i]), [float(x) for x in rays_buf[i]]))
        return states

    # ------------------------------------------------------------------
    # Live Queue Synchronization, Hot-Deploy, and Hot-Reorder
    # ------------------------------------------------------------------
    def _status_code_to_str(self, code: int) -> str:
        mapping = {0: "INACTIVE", 1: "PENDING", 2: "ASSIGNED", 3: "CARRYING", 4: "DELIVERED"}
        return mapping.get(int(code), str(code))

    def _sync_order_book_from_snn(self) -> None:
        if self.snn_env is None:
            return
        env = self.snn_env
        total = int(env.tpl_total_items[0].item()) if hasattr(env, "tpl_total_items") else env.item_status.shape[1]
        statuses = env.item_status[0, :total].detach().cpu().tolist()
        bays = env.item_bay[0, :total].detach().cpu().tolist() if hasattr(env, "item_bay") else [0] * total
        stations = env.item_station[0, :total].detach().cpu().tolist() if hasattr(env, "item_station") else [0] * total
        priorities = env.item_priority[0, :total].detach().cpu().tolist() if hasattr(env, "item_priority") else list(range(total))

        self.delivered_count = sum(1 for s in statuses if int(s) == 4)
        book: List[Dict[str, Any]] = []
        for idx in range(total):
            st = int(statuses[idx])
            if st == 0:
                continue
            b_idx = int(bays[idx])
            s_idx = int(stations[idx])
            b_name = self.bay_names[b_idx] if 0 <= b_idx < len(self.bay_names) else f"bay_{b_idx}"
            s_name = self.station_names[s_idx] if 0 <= s_idx < len(self.station_names) else f"station_{s_idx}"
            book.append({
                "id": idx + 1,
                "batch": 1 + idx // 4,
                "bay": b_name,
                "station": s_name,
                "priority": float(priorities[idx]),
                "status": self._status_code_to_str(st),
                "slot": idx,
            })
        self.order_book = book

    def _get_greedy_items_list(self) -> Optional[List[Any]]:
        if self.greedy_sim is None:
            return None
        bq = getattr(self.greedy_sim, "batch_queue", None)
        if bq is None:
            return None
        for attr in ("items", "orders", "queue"):
            lst = getattr(bq, attr, None)
            if isinstance(lst, list):
                return lst
        if hasattr(bq, "batches") and isinstance(bq.batches, list):
            flat = []
            for b in bq.batches:
                b_items = getattr(b, "items", getattr(b, "orders", []))
                flat.extend(b_items)
            return flat
        return None

    def _sync_order_book_from_greedy(self) -> None:
        items = self._get_greedy_items_list()
        if items is None:
            return
        book: List[Dict[str, Any]] = []
        delivered = 0
        for idx, it in enumerate(items):
            raw_st = getattr(it, "status", getattr(it, "state", "PENDING"))
            st_str = getattr(raw_st, "value", str(raw_st)).upper()
            if "DELIVER" in st_str or "DONE" in st_str or "COMPLETE" in st_str:
                delivered += 1
            bay = str(getattr(it, "bay", getattr(it, "bay_id", getattr(it, "pickup_bay", "?"))))
            station = str(getattr(it, "station", getattr(it, "station_id", getattr(it, "delivery_station", "?"))))
            prio = float(getattr(it, "priority", idx))
            batch_id = getattr(it, "batch_id", 1)
            item_id = getattr(it, "id", getattr(it, "item_id", idx + 1))
            book.append({
                "id": item_id,
                "batch": batch_id,
                "bay": bay,
                "station": station,
                "priority": prio,
                "status": st_str,
                "slot": idx,
            })
        self.delivered_count = delivered
        self.order_book = book

    def hot_deploy_batch(self, items_spec: List[Tuple[str, str, int]]) -> int:
        """Hot-deploy a batch of (bay_name, station_name, priority) while simulation is running."""
        if not items_spec:
            return 0
        added = 0
        if self.mode == "snn" and self.snn_env is not None:
            env = self.snn_env
            max_cap = env.item_status.shape[1]
            cur_total = int(env.tpl_total_items[0].item()) if hasattr(env, "tpl_total_items") else 0
            for bay_name, station_name, prio in items_spec:
                if cur_total >= max_cap:
                    break
                b_idx = self.bay_names.index(bay_name) if bay_name in self.bay_names else 0
                s_idx = self.station_names.index(station_name) if station_name in self.station_names else 0
                if hasattr(env, "item_bay"):
                    env.item_bay[0, cur_total] = b_idx
                if hasattr(env, "item_station"):
                    env.item_station[0, cur_total] = s_idx
                if hasattr(env, "item_priority"):
                    env.item_priority[0, cur_total] = prio
                if hasattr(env, "t_activated"):
                    env.t_activated[0, cur_total] = env.sim_time[0]
                elif hasattr(env, "item_t_activated"):
                    env.item_t_activated[0, cur_total] = env.sim_time[0]
                env.item_status[0, cur_total] = 1  # PENDING
                cur_total += 1
                added += 1
            if hasattr(env, "tpl_total_items"):
                env.tpl_total_items[0] = cur_total
            if hasattr(env, "done_mask"):
                env.done_mask[0] = False
            self._sync_order_book_from_snn()
            return added

        if self.mode == "greedy" and self.greedy_sim is not None:
            bq = getattr(self.greedy_sim, "batch_queue", None)
            if bq is None:
                return 0
            # Try native batch_queue APIs first
            for fn_name in ("add_batch", "inject_batch", "push_batch"):
                if hasattr(bq, fn_name):
                    try:
                        getattr(bq, fn_name)([(b, s) for b, s, _ in items_spec])
                        self._sync_order_book_from_greedy()
                        return len(items_spec)
                    except TypeError:
                        pass
            for fn_name in ("add_item", "add_order", "inject_item"):
                if hasattr(bq, fn_name):
                    for bay_name, station_name, _ in items_spec:
                        try:
                            getattr(bq, fn_name)(bay_name, station_name)
                            added += 1
                        except TypeError:
                            pass
                    if added > 0:
                        self._sync_order_book_from_greedy()
                        return added
            # Fallback: clone an existing item dataclass/object in-place
            items = self._get_greedy_items_list()
            if items:
                import copy
                template = items[-1]
                for bay_name, station_name, prio in items_spec:
                    new_it = copy.deepcopy(template)
                    for k, v in (
                        ("bay", bay_name), ("bay_id", bay_name), ("pickup_bay", bay_name),
                        ("station", station_name), ("station_id", station_name), ("delivery_station", station_name),
                        ("priority", prio),
                    ):
                        if hasattr(new_it, k):
                            setattr(new_it, k, v)
                    if hasattr(new_it, "status"):
                        st_cls = type(new_it.status)
                        if hasattr(st_cls, "PENDING"):
                            new_it.status = st_cls.PENDING
                        elif isinstance(new_it.status, str):
                            new_it.status = "pending"
                    if hasattr(new_it, "id"):
                        new_it.id = len(items) + 1
                    items.append(new_it)
                    added += 1
                self._sync_order_book_from_greedy()
        return added

    def hot_reorder_pending(self, slot_idx: int, direction: str) -> bool:
        """Hot-reorder a pending order while running: direction in {'up', 'down', 'top', 'shuffle'}."""
        if self.mode == "snn" and self.snn_env is not None:
            env = self.snn_env
            total = int(env.tpl_total_items[0].item()) if hasattr(env, "tpl_total_items") else env.item_status.shape[1]
            pending_slots = [i for i in range(total) if int(env.item_status[0, i].item()) == 1]
            if len(pending_slots) < 2:
                return False

            if direction == "shuffle":
                shuffled = list(pending_slots)
                random.shuffle(shuffled)
                for attr in ("item_bay", "item_station", "item_priority"):
                    if hasattr(env, attr):
                        t = getattr(env, attr)
                        t[0, pending_slots] = t[0, shuffled].clone()
                self._sync_order_book_from_snn()
                return True

            if slot_idx not in pending_slots:
                return False
            pos = pending_slots.index(slot_idx)
            if direction == "up" and pos > 0:
                target_slot = pending_slots[pos - 1]
                self._swap_snn_slots(env, slot_idx, target_slot)
                return True
            if direction == "down" and pos < len(pending_slots) - 1:
                target_slot = pending_slots[pos + 1]
                self._swap_snn_slots(env, slot_idx, target_slot)
                return True
            if direction == "top" and pos > 0:
                for k in range(pos, 0, -1):
                    self._swap_snn_slots(env, pending_slots[k], pending_slots[k - 1])
                if hasattr(env, "item_priority"):
                    min_p = float(env.item_priority[0, pending_slots].min().item())
                    env.item_priority[0, pending_slots[0]] = min_p - 1.0
                self._sync_order_book_from_snn()
                return True
            return False

        # Greedy mode live reorder
        items = self._get_greedy_items_list()
        if not items:
            return False
        pending_slots = [
            i for i, it in enumerate(items)
            if "PENDING" in str(getattr(getattr(it, "status", "PENDING"), "value", getattr(it, "status", "PENDING"))).upper()
        ]
        if len(pending_slots) < 2:
            return False
        if direction == "shuffle":
            vals = [items[i] for i in pending_slots]
            random.shuffle(vals)
            for idx, val in zip(pending_slots, vals):
                items[idx] = val
            self._sync_order_book_from_greedy()
            return True
        if slot_idx not in pending_slots:
            return False
        pos = pending_slots.index(slot_idx)
        if direction == "up" and pos > 0:
            a, b = pending_slots[pos], pending_slots[pos - 1]
            items[a], items[b] = items[b], items[a]
            self._sync_order_book_from_greedy()
            return True
        if direction == "down" and pos < len(pending_slots) - 1:
            a, b = pending_slots[pos], pending_slots[pos + 1]
            items[a], items[b] = items[b], items[a]
            self._sync_order_book_from_greedy()
            return True
        if direction == "top" and pos > 0:
            item_obj = items.pop(slot_idx)
            items.insert(pending_slots[0], item_obj)
            self._sync_order_book_from_greedy()
            return True
        return False

    def _swap_snn_slots(self, env: Any, a: int, b: int) -> None:
        for attr in ("item_bay", "item_station", "item_priority", "t_activated", "item_t_activated"):
            if hasattr(env, attr):
                t = getattr(env, attr)
                tmp = t[0, a].clone()
                t[0, a] = t[0, b]
                t[0, b] = tmp
        self._sync_order_book_from_snn()


class WarehouseTestWindow:
    """Tkinter GUI Test Window for Greedy & Trained SNN Orchestration."""

    def __init__(self, seed: int = 42, initial_weights: Optional[str] = None):
        self.backend = SimulationBackend(seed=seed)
        self.running = False
        self.show_trails = False
        self.speed_mult = 1.0

        # ~5 second rolling position history per robot (100 steps at dt=0.05s)
        self.trails: List[Deque[Tuple[float, float]]] = [
            collections.deque(maxlen=TRAIL_MAXLEN) for _ in range(self.backend.num_robots)
        ]
        # Staged draft batch orders before deploying
        self.draft_batch: List[Tuple[str, str, int]] = []

        self.root = tk.Tk()
        self.root.title("Khepera 4 Warehouse Test Window — Greedy vs Trained SNN")
        self.root.geometry("1220x740")
        self.root.configure(bg="#1e222a")

        self._build_ui()

        # Auto-load ./best_snn_weights.pt if present or provided
        candidate = initial_weights or (DEFAULT_WEIGHTS_PATH if os.path.exists(DEFAULT_WEIGHTS_PATH) else None)
        if candidate and os.path.exists(candidate):
            try:
                info = self.backend.load_weights(candidate)
                self.weights_label_var.set(info)
            except Exception as exc:
                self.weights_label_var.set(f"Default weights error: {exc}")

        self._refresh_queue_ui()
        self._render_canvas()

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass

        main_frame = ttk.Frame(self.root, padding=8)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Left: 2D Map Canvas
        left_frame = ttk.Frame(main_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.canvas_w = 760
        self.canvas_h = 570
        self.canvas = tk.Canvas(
            left_frame,
            width=self.canvas_w,
            height=self.canvas_h,
            bg="#f8f9fa",
            highlightthickness=2,
            highlightbackground="#3b4252",
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=(0, 8))

        # Bottom Telemetry Bar
        self.status_var = tk.StringVar(value="Mode: GREEDY | t = 0.00s | Delivered: 0 | Collisions: 0")
        status_lbl = ttk.Label(left_frame, textvariable=self.status_var, font=("Consolas", 11, "bold"))
        status_lbl.pack(fill=tk.X, pady=(6, 0))

        # Right: Control Panel
        right_frame = ttk.Frame(main_frame, width=410)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)

        # 1. Controller Selection & Weights Loader
        ctrl_box = ttk.LabelFrame(right_frame, text="1. Controller & Weights", padding=6)
        ctrl_box.pack(fill=tk.X, pady=(0, 6))

        self.mode_var = tk.StringVar(value="greedy")
        mode_row = ttk.Frame(ctrl_box)
        mode_row.pack(fill=tk.X)
        ttk.Radiobutton(mode_row, text="Default Greedy", variable=self.mode_var, value="greedy", command=self._on_mode_change).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(mode_row, text="Trained SNN (.pt)", variable=self.mode_var, value="snn", command=self._on_mode_change).pack(side=tk.LEFT)

        ttk.Button(ctrl_box, text="Load Trained Weights (.pt)...", command=self._on_load_weights).pack(fill=tk.X, pady=(6, 2))
        self.weights_label_var = tk.StringVar(value="No weights loaded (using Greedy)")
        ttk.Label(ctrl_box, textvariable=self.weights_label_var, wraplength=380, font=("TkDefaultFont", 8)).pack(fill=tk.X)

        # 2. Simulation Playback & 5s Trail Toggle
        sim_box = ttk.LabelFrame(right_frame, text="2. Simulation & Visualization", padding=6)
        sim_box.pack(fill=tk.X, pady=(0, 6))

        btn_row = ttk.Frame(sim_box)
        btn_row.pack(fill=tk.X)
        self.play_btn = ttk.Button(btn_row, text="▶ Run", command=self._toggle_run)
        self.play_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(btn_row, text="Step", command=self._step_once).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)
        ttk.Button(btn_row, text="Reset", command=self._on_reset).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))

        trail_row = ttk.Frame(sim_box)
        trail_row.pack(fill=tk.X, pady=(6, 0))
        self.trail_btn = ttk.Button(trail_row, text="Show 5s Robot Trail: OFF", command=self._toggle_trails)
        self.trail_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(trail_row, text="Clear Trails", command=self._clear_trails).pack(side=tk.LEFT, padx=(3, 0))

        spd_row = ttk.Frame(sim_box)
        spd_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(spd_row, text="Speed:").pack(side=tk.LEFT)
        self.speed_var = tk.DoubleVar(value=1.0)
        ttk.Scale(spd_row, from_=0.5, to=4.0, variable=self.speed_var, orient=tk.HORIZONTAL).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)

        # 3. Create Batch Order & Deploy (supports hot-deploy while running)
        batch_box = ttk.LabelFrame(right_frame, text="3. Create Batch Order & Deploy", padding=6)
        batch_box.pack(fill=tk.X, pady=(0, 6))

        form_row = ttk.Frame(batch_box)
        form_row.pack(fill=tk.X)
        ttk.Label(form_row, text="Bay:").pack(side=tk.LEFT)
        self.bay_var = tk.StringVar(value=self.backend.bay_names[0])
        ttk.Combobox(form_row, textvariable=self.bay_var, values=self.backend.bay_names, width=11, state="readonly").pack(side=tk.LEFT, padx=(2, 6))

        ttk.Label(form_row, text="Station:").pack(side=tk.LEFT)
        self.station_var = tk.StringVar(value=self.backend.station_names[0])
        ttk.Combobox(form_row, textvariable=self.station_var, values=self.backend.station_names, width=13, state="readonly").pack(side=tk.LEFT, padx=2)

        qty_row = ttk.Frame(batch_box)
        qty_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(qty_row, text="Qty:").pack(side=tk.LEFT)
        self.qty_var = tk.IntVar(value=1)
        ttk.Spinbox(qty_row, from_=1, to=15, textvariable=self.qty_var, width=4).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(qty_row, text="Priority:").pack(side=tk.LEFT)
        self.prio_var = tk.IntVar(value=1)
        ttk.Spinbox(qty_row, from_=0, to=99, textvariable=self.prio_var, width=4).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Button(qty_row, text="+ Add to Batch", command=self._on_add_draft_item).pack(side=tk.RIGHT, expand=True, fill=tk.X)

        self.draft_var = tk.StringVar(value="Draft Batch: (empty)")
        ttk.Label(batch_box, textvariable=self.draft_var, wraplength=380, font=("TkDefaultFont", 8)).pack(fill=tk.X, pady=(4, 4))

        deploy_row = ttk.Frame(batch_box)
        deploy_row.pack(fill=tk.X)
        ttk.Button(deploy_row, text="Create & Deploy Batch", command=self._on_deploy_draft).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(deploy_row, text="Hot-Deploy Random (3)", command=self._on_hot_deploy_random).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))

        # 4. Live Queue & Hot-Reorder While Running
        queue_box = ttk.LabelFrame(right_frame, text="4. Live Order Queue (Hot-Reorder)", padding=6)
        queue_box.pack(fill=tk.BOTH, expand=True)

        self.queue_listbox = tk.Listbox(queue_box, font=("Consolas", 9), selectmode=tk.SINGLE, height=11)
        self.queue_listbox.pack(fill=tk.BOTH, expand=True)

        reorder_row = ttk.Frame(queue_box)
        reorder_row.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(reorder_row, text="↑ Up", command=lambda: self._on_reorder("up")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(reorder_row, text="↓ Down", command=lambda: self._on_reorder("down")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(reorder_row, text="⚡ Top", command=lambda: self._on_reorder("top")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)
        ttk.Button(reorder_row, text="🔀 Shuffle", command=lambda: self._on_reorder("shuffle")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=2)

    # ------------------------------------------------------------------
    # Event Handlers
    # ------------------------------------------------------------------
    def _on_load_weights(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Trained SNN Weights (.pt)",
            initialdir=os.getcwd(),
            filetypes=[("PyTorch Weights", "*.pt *.pth"), ("All Files", "*.*")],
        )
        if not path:
            return
        try:
            info = self.backend.load_weights(path)
            self.weights_label_var.set(info)
            self.mode_var.set("snn")
            self._on_mode_change()
        except Exception as exc:
            messagebox.showerror("Load Weights Failed", str(exc))

    def _on_mode_change(self) -> None:
        target = self.mode_var.get()
        if target == "snn" and self.backend.checkpoint is None:
            messagebox.showwarning("Weights Required", "Please load a trained weights (.pt) file first.")
            self.mode_var.set("greedy")
            return
        self.running = False
        self.play_btn.configure(text="▶ Run")
        try:
            self.backend.reset(mode=target)
            self._clear_trails()
            self._refresh_queue_ui()
            self._render_canvas()
        except Exception as exc:
            messagebox.showerror("Mode Switch Error", str(exc))
            self.mode_var.set("greedy")

    def _toggle_run(self) -> None:
        self.running = not self.running
        self.play_btn.configure(text="⏸ Pause" if self.running else "▶ Run")
        if self.running:
            self._tick_loop()

    def _step_once(self) -> None:
        self.running = False
        self.play_btn.configure(text="▶ Run")
        self._advance_sim(1)

    def _on_reset(self) -> None:
        self.running = False
        self.play_btn.configure(text="▶ Run")
        self.backend.reset(mode=self.mode_var.get())
        self._clear_trails()
        self._refresh_queue_ui()
        self._render_canvas()

    def _toggle_trails(self) -> None:
        self.show_trails = not self.show_trails
        self.trail_btn.configure(text=f"Show 5s Robot Trail: {'ON' if self.show_trails else 'OFF'}")
        self._render_canvas()

    def _clear_trails(self) -> None:
        self.trails = [collections.deque(maxlen=TRAIL_MAXLEN) for _ in range(self.backend.num_robots)]
        self._render_canvas()

    def _on_add_draft_item(self) -> None:
        bay = self.bay_var.get()
        station = self.station_var.get()
        qty = max(1, int(self.qty_var.get()))
        prio = int(self.prio_var.get())
        for _ in range(qty):
            self.draft_batch.append((bay, station, prio))
        self.draft_var.set(f"Draft Batch ({len(self.draft_batch)} items): " + ", ".join(f"{b}->{s}" for b, s, _ in self.draft_batch[:4]) + ("..." if len(self.draft_batch) > 4 else ""))

    def _on_deploy_draft(self) -> None:
        if not self.draft_batch:
            # If user clicked deploy without adding, deploy the currently selected bay/station/qty directly
            self._on_add_draft_item()
        added = self.backend.hot_deploy_batch(self.draft_batch)
        self.draft_batch.clear()
        self.draft_var.set(f"Deployed {added} item(s) live at t={self.backend.sim_time:.1f}s!")
        self._refresh_queue_ui()

    def _on_hot_deploy_random(self) -> None:
        items = [
            (random.choice(self.backend.bay_names), random.choice(self.backend.station_names), 0)
            for _ in range(3)
        ]
        added = self.backend.hot_deploy_batch(items)
        self.draft_var.set(f"Hot-deployed {added} random item(s) at t={self.backend.sim_time:.1f}s!")
        self._refresh_queue_ui()

    def _on_reorder(self, direction: str) -> None:
        if direction == "shuffle":
            self.backend.hot_reorder_pending(-1, "shuffle")
            self._refresh_queue_ui()
            return
        sel = self.queue_listbox.curselection()
        if not sel:
            return
        idx = sel[0]
        if idx >= len(self.backend.order_book):
            return
        slot = self.backend.order_book[idx]["slot"]
        moved = self.backend.hot_reorder_pending(slot, direction)
        if moved:
            self._refresh_queue_ui()

    # ------------------------------------------------------------------
    # Simulation Loop & 2D Rendering
    # ------------------------------------------------------------------
    def _advance_sim(self, n_steps: int = 1) -> None:
        for _ in range(n_steps):
            self.backend.step(DT)
            states = self.backend.get_robot_states()
            for i, (x, y, _, _) in enumerate(states):
                if i < len(self.trails):
                    self.trails[i].append((x, y))
        self._refresh_queue_ui()
        self._render_canvas()

    def _tick_loop(self) -> None:
        if not self.running:
            return
        steps_per_frame = max(1, int(round(self.speed_var.get())))
        self._advance_sim(steps_per_frame)
        delay_ms = max(15, int(round(DT * 1000 / max(0.5, self.speed_var.get()))))
        self.root.after(delay_ms, self._tick_loop)

    def _refresh_queue_ui(self) -> None:
        sel = self.queue_listbox.curselection()
        prev_idx = sel[0] if sel else None
        self.queue_listbox.delete(0, tk.END)
        for o in self.backend.order_book:
            line = f"#{o['id']:<2} [{o['status'][:4]}] {o['bay']} -> {o['station']} (p={o['priority']:.0f})"
            self.queue_listbox.insert(tk.END, line)
        if prev_idx is not None and prev_idx < self.queue_listbox.size():
            self.queue_listbox.selection_set(prev_idx)

        self.status_var.set(
            f"Mode: {self.backend.mode.upper()} | t = {self.backend.sim_time:6.2f}s | "
            f"Delivered: {self.backend.delivered_count}/{len(self.backend.order_book)} | "
            f"Collisions: {self.backend.collision_count}"
        )

    def _world_to_canvas(self, x: float, y: float) -> Tuple[float, float]:
        w = max(200, self.canvas.winfo_width() or self.canvas_w)
        h = max(200, self.canvas.winfo_height() or self.canvas_h)
        pad = 24
        scale = min((w - 2 * pad) / 8.0, (h - 2 * pad) / 6.0)
        ox = (w - 8.0 * scale) / 2.0
        oy = (h - 6.0 * scale) / 2.0
        return ox + x * scale, oy + (6.0 - y) * scale

    def _render_canvas(self) -> None:
        c = self.canvas
        c.delete("all")

        # Outer boundary (8m x 6m)
        x0, y0 = self._world_to_canvas(0.0, 6.0)
        x1, y1 = self._world_to_canvas(8.0, 0.0)
        c.create_rectangle(x0, y0, x1, y1, outline="#2e3440", width=3, fill="#ffffff")

        # Draw central obstacles (from WorldMap or standard warehouse geometry)
        obstacles = getattr(self.backend.wmap, "obstacles", None)
        if obstacles:
            for obs in obstacles:
                if hasattr(obs, "x"):
                    rx0, ry0 = self._world_to_canvas(obs.x, obs.y + obs.h)
                    rx1, ry1 = self._world_to_canvas(obs.x + obs.w, obs.y)
                    c.create_rectangle(rx0, ry0, rx1, ry1, fill="#5d6878", outline="#2e3440")
                elif isinstance(obs, (tuple, list)) and len(obs) == 4:
                    rx0, ry0 = self._world_to_canvas(obs[0], obs[3])
                    rx1, ry1 = self._world_to_canvas(obs[2], obs[1])
                    c.create_rectangle(rx0, ry0, rx1, ry1, fill="#5d6878", outline="#2e3440")
        else:
            for bx0, by0, bx1, by1 in [(1.2, 2.3, 2.8, 3.7), (4.4, 2.3, 6.0, 3.7)]:
                rx0, ry0 = self._world_to_canvas(bx0, by1)
                rx1, ry1 = self._world_to_canvas(bx1, by0)
                c.create_rectangle(rx0, ry0, rx1, ry1, fill="#5d6878", outline="#2e3440")

        # Draw pickup bays (orange squares) & delivery stations (green triangles)
        for bx in (1.2, 2.4, 3.6, 4.8, 6.0):
            px, py = self._world_to_canvas(bx, 5.4)
            c.create_rectangle(px - 7, py - 7, px + 7, py + 7, fill="#f77f00", outline="#b45309")
        for sx in (1.5, 3.0):
            px, py = self._world_to_canvas(sx, 0.6)
            c.create_polygon(px, py - 8, px - 8, py + 7, px + 8, py + 7, fill="#2a9d8f", outline="#1b4332")

        # Draw ~5-second robot trails (100 ticks at dt=0.05s)
        if self.show_trails:
            for i, dq in enumerate(self.trails):
                if len(dq) < 2:
                    continue
                col = ROBOT_COLORS[i % len(ROBOT_COLORS)]
                pts = list(dq)
                # Draw in 5 segments with increasing width so newest points stand out
                n = len(pts)
                seg_size = max(1, n // 5)
                for seg_idx in range(0, n - 1, seg_size):
                    sub = pts[seg_idx : min(n, seg_idx + seg_size + 1)]
                    if len(sub) < 2:
                        continue
                    coords: List[float] = []
                    for wx, wy in sub:
                        cx, cy = self._world_to_canvas(wx, wy)
                        coords.extend([cx, cy])
                    width = 1.0 + 2.5 * ((seg_idx + 1) / max(1, n))
                    c.create_line(*coords, fill=col, width=width, smooth=True)

        # Draw robots + ultrasonic rays + heading
        states = self.backend.get_robot_states()
        for i, (rx, ry, th, rays) in enumerate(states):
            col = ROBOT_COLORS[i % len(ROBOT_COLORS)]
            cx, cy = self._world_to_canvas(rx, ry)

            # Ultrasonic rays
            angles = self.backend.ray_angles if len(rays) == len(self.backend.ray_angles) else np.linspace(-0.26, 0.26, len(rays))
            for dist, a_off in zip(rays, angles):
                ex, ey = self._world_to_canvas(rx + dist * math.cos(th + a_off), ry + dist * math.sin(th + a_off))
                c.create_line(cx, cy, ex, ey, fill="#40c057", width=1)

            # Robot body
            rad = 9
            c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill=col, outline="#111111", width=2)
            hx, hy = self._world_to_canvas(rx + 0.14 * math.cos(th), ry + 0.14 * math.sin(th))
            c.create_line(cx, cy, hx, hy, fill="#ffffff", width=2)
            c.create_text(cx, cy - 15, text=f"R{i}", fill="#111111", font=("Consolas", 8, "bold"))

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Interactive Greedy/SNN Warehouse Test Window")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--weights", type=str, default="", help="Optional path to best_snn_weights.pt")
    args = parser.parse_args()
    app = WarehouseTestWindow(seed=args.seed, initial_weights=args.weights or None)
    app.run()


if __name__ == "__main__":
    main()
