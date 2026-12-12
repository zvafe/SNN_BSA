"""Live CT-SGNN Inspector for v0.5 (Probe, Snapshot, and Tkinter Panel).

Non-invasively instruments SGNNOrchestratorNet (and gracefully degrades for
DenseGNNOrchestratorNet) using PyTorch forward hooks without modifying any
forward pass math, tensor shapes, or membrane decay behavior.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Tuple

try:
    import tkinter as tk
    from tkinter import ttk
    from . import ui_theme as T
    _HAS_TK = True
except ImportError:  # Headless environment (e.g., Google Colab without python3-tk)
    tk = None  # type: ignore[assignment]
    ttk = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _HAS_TK = False

import snntorch as snn
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sgnn_orchestrator import (
    SGNNOrchestratorPolicy,
    build_hetero_graph,
    decode_assignments,
)

if TYPE_CHECKING:
    from .dot_sim import DotWarehouseSim

LIF_MODULE_NAMES: Tuple[str, ...] = (
    "lif1_robot",
    "lif1_task",
    "lif1_station",
    "lif1_roadmap",
    "lif2_robot",
    "lif2_task",
    "lif2_station",
    "lif2_roadmap",
)

MEMBRANE_NAMES: Tuple[str, ...] = (
    "mem1_robot",
    "mem2_robot",
    "mem1_station",
    "mem2_station",
)

EDGE_FEATURE_NAMES: Tuple[str, ...] = (
    "dist_robot_bay",
    "dist_bay_intake",
    "dc_load_ratio",
    "deadline_slack",
    "soc_after_trip",
)


@dataclass
class DecisionSnapshot:
    """Complete CPU-detached snapshot of a single CT-SGNN decision epoch."""

    # Timing & Memory
    epoch_idx: int
    sim_time: float
    dt_k: float
    decay_factor: float
    pre_mem: Dict[str, torch.Tensor]
    post_mem: Dict[str, torch.Tensor]

    # Spiking Activity
    spikes: Dict[str, torch.Tensor]  # name -> [T_sub, N_nodes, hidden_dim]
    mean_rate: float
    target_spike_rate: float
    homeo_loss: float

    # Graph & Decision Trace
    robot_ids: List[int]
    task_uids: List[str]
    task_items: List[str]
    candidate_bays: List[str]
    idle_mask: torch.Tensor
    avail_mask: torch.Tensor
    assign_logits: torch.Tensor  # [N_r, N_t + 1]
    assign_probs: torch.Tensor   # [N_r, N_t + 1]
    edge_attr: torch.Tensor      # [N_r, N_t, 5]
    decode_order: List[int]
    chosen: Dict[int, int]

    # Extended Live Graph Diagram fields
    is_spiking: bool = True
    lif_mem: Dict[str, torch.Tensor] = None  # type: ignore[assignment]
    enc_norms: Dict[str, torch.Tensor] = None  # type: ignore[assignment]
    dense_acts: Dict[str, torch.Tensor] = None  # type: ignore[assignment]
    station_ids: List[str] = None  # type: ignore[assignment]
    station_queue_counts: List[int] = None  # type: ignore[assignment]
    robot_states_info: List[Dict[str, Any]] = None  # type: ignore[assignment]
    task_meta_info: List[Dict[str, Any]] = None  # type: ignore[assignment]
    roadmap_count: int = 0

    def __post_init__(self) -> None:
        if self.lif_mem is None:
            self.lif_mem = {}
        if self.enc_norms is None:
            self.enc_norms = {}
        if self.dense_acts is None:
            self.dense_acts = {}
        if self.station_ids is None:
            self.station_ids = []
        if self.station_queue_counts is None:
            self.station_queue_counts = []
        if self.robot_states_info is None:
            self.robot_states_info = []
        if self.task_meta_info is None:
            self.task_meta_info = []


ENC_MODULE_NAMES: Tuple[str, ...] = (
    "enc_robot",
    "enc_task",
    "enc_station",
    "enc_roadmap",
)


class SGNNProbe:
    """Non-invasive forward-hook probe and execution wrapper for SGNN policies."""

    def __init__(self, model: Optional[nn.Module] = None, maxlen: int = 50) -> None:
        self.history: Deque[DecisionSnapshot] = collections.deque(maxlen=maxlen)
        self._epoch_idx: int = 0
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._spike_buffers: Dict[str, List[torch.Tensor]] = {}
        self._mem_buffers: Dict[str, List[torch.Tensor]] = {}
        self._enc_buffers: Dict[str, torch.Tensor] = {}
        self._conv_buffers: Dict[str, Dict[str, torch.Tensor]] = {}
        self._hooked_model: Optional[nn.Module] = None

        if model is not None:
            self.attach(model)

    def attach(self, model: nn.Module) -> None:
        """Register forward hooks on LIF, encoder, and conv modules in ``model``."""
        self.remove_hooks()
        self._hooked_model = model
        for name in LIF_MODULE_NAMES:
            mod = getattr(model, name, None)
            if isinstance(mod, snn.Leaky):
                handle = mod.register_forward_hook(self._make_lif_hook(name))
                self._hooks.append(handle)
        for enc_name in ENC_MODULE_NAMES:
            mod = getattr(model, enc_name, None)
            if isinstance(mod, nn.Module):
                ntype = enc_name.replace("enc_", "")
                handle = mod.register_forward_hook(self._make_enc_hook(ntype))
                self._hooks.append(handle)
        for conv_name in ("conv1", "conv2"):
            mod = getattr(model, conv_name, None)
            if isinstance(mod, nn.Module):
                handle = mod.register_forward_hook(self._make_conv_hook(conv_name))
                self._hooks.append(handle)

    def remove_hooks(self) -> None:
        """Detach any previously registered forward hooks."""
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._hooked_model = None

    def _make_lif_hook(self, name: str):
        def _hook(_module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
            if isinstance(output, tuple) and len(output) >= 2:
                spk, mem = output[0], output[1]
            elif isinstance(output, tuple) and len(output) == 1:
                spk, mem = output[0], None
            else:
                spk, mem = output, None
            if isinstance(spk, torch.Tensor):
                self._spike_buffers.setdefault(name, []).append(spk.detach().cpu())
            if isinstance(mem, torch.Tensor):
                self._mem_buffers.setdefault(name, []).append(mem.detach().cpu())

        return _hook

    def _make_enc_hook(self, ntype: str):
        def _hook(_module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
            if isinstance(output, torch.Tensor):
                self._enc_buffers[ntype] = F.silu(output).detach().cpu()

        return _hook

    def _make_conv_hook(self, conv_name: str):
        def _hook(_module: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> None:
            if isinstance(output, dict):
                self._conv_buffers[conv_name] = {
                    k: v.detach().cpu() for k, v in output.items() if isinstance(v, torch.Tensor)
                }

        return _hook

    def reset(self) -> None:
        """Clear captured snapshot history and epoch counter."""
        self.history.clear()
        self._epoch_idx = 0
        self._spike_buffers.clear()
        self._mem_buffers.clear()
        self._enc_buffers.clear()
        self._conv_buffers.clear()

    @staticmethod
    def _snapshot_membranes(model: nn.Module) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for name in MEMBRANE_NAMES:
            t = getattr(model, name, None)
            if isinstance(t, torch.Tensor):
                out[name] = t.detach().cpu().clone()
        return out

    @torch.no_grad()
    def step_and_capture(
        self,
        policy: SGNNOrchestratorPolicy,
        sim: "DotWarehouseSim",
        dt_k: float = 0.1,
    ) -> Optional[DecisionSnapshot]:
        """Run one orchestration decision step and capture a DecisionSnapshot.

        Returns None without mutating history when there are no available
        candidate tasks (matching SGNNOrchestratorPolicy.step_orchestrate).
        """
        if self._hooked_model is not policy.model:
            self.attach(policy.model)

        data, meta = build_hetero_graph(sim, dt_k=dt_k, device=policy.device)
        if len(meta.candidate_items) == 0 or not bool(meta.avail_mask.any().item()):
            return None

        pre_mem = self._snapshot_membranes(policy.model)
        self._spike_buffers.clear()
        self._mem_buffers.clear()
        self._enc_buffers.clear()
        self._conv_buffers.clear()

        assign_logits, homeo_loss, mean_rate = policy.model(data, dt_k=dt_k)
        policy.last_mean_rate = float(mean_rate.item())

        chosen, _, _ = decode_assignments(
            assign_logits,
            meta.idle_mask,
            meta.avail_mask,
            deterministic=policy.deterministic,
        )
        for r_idx, t_idx in chosen.items():
            rid = meta.robot_ids[r_idx]
            item = meta.candidate_items[t_idx]
            bay_id = meta.candidate_bays[t_idx]
            sim.assign_task(rid, item.item_uid, bay_id, item.at_location)

        post_mem = self._snapshot_membranes(policy.model)
        # On the very first step, persistent membranes start as None -> zeros in forward()
        for name, post_t in post_mem.items():
            if name not in pre_mem:
                pre_mem[name] = torch.zeros_like(post_t)

        spikes: Dict[str, torch.Tensor] = {}
        lif_mem: Dict[str, torch.Tensor] = {}
        for name in LIF_MODULE_NAMES:
            buf = self._spike_buffers.get(name)
            if buf:
                spikes[name] = torch.stack(buf, dim=0)  # [T_sub, N_nodes, hidden_dim]
            mbuf = self._mem_buffers.get(name)
            if mbuf:
                lif_mem[name] = torch.stack(mbuf, dim=0)  # [T_sub, N_nodes, hidden_dim]

        is_spiking = len(spikes) > 0
        enc_norms: Dict[str, torch.Tensor] = {
            k: v.norm(dim=-1) for k, v in self._enc_buffers.items()
        }
        dense_acts: Dict[str, torch.Tensor] = {}
        if not is_spiking:
            for layer_idx, conv_name in ((1, "conv1"), (2, "conv2")):
                conv_out = self._conv_buffers.get(conv_name, {})
                for ntype, h_t in conv_out.items():
                    enc_t = self._enc_buffers.get(ntype)
                    if enc_t is not None and enc_t.shape == h_t.shape:
                        dense_acts[f"layer{layer_idx}_{ntype}"] = F.silu(enc_t + h_t)

        self._spike_buffers.clear()
        self._mem_buffers.clear()
        self._enc_buffers.clear()
        self._conv_buffers.clear()

        tau_mem = float(getattr(policy.model, "tau_mem", 5.0))
        decay_factor = math.exp(-max(0.0, float(dt_k)) / tau_mem) if tau_mem > 0 else 0.0
        target_rate = float(getattr(policy.model, "target_spike_rate", 0.15))

        n_r = len(meta.robot_ids)
        n_t = len(meta.candidate_items)
        logits_cpu = assign_logits.detach().cpu()
        probs_cpu = F.softmax(logits_cpu, dim=-1)

        task_probs = F.softmax(logits_cpu[:, :n_t], dim=-1)
        max_probs, _ = task_probs.max(dim=-1)
        decode_order = torch.argsort(max_probs, descending=True).tolist()

        edge_attr_cpu = (
            data["robot", "to_task", "task"].edge_attr.view(n_r, n_t, 5).detach().cpu()
        )

        # Physical entity metadata for interactive diagram tooltips
        states = sim.interpreter.get_states()
        controller = getattr(sim, "controller", None)
        robot_states_info: List[Dict[str, Any]] = []
        for idx, rid in enumerate(meta.robot_ids):
            st = states[rid]
            robot_states_info.append({
                "rid": rid,
                "x": float(st.x),
                "y": float(st.y),
                "soc": float(controller.get_soc(rid)) if controller is not None else 1.0,
                "carrying": st.carrying,
                "is_charging": bool(controller.is_charging(rid)) if controller is not None else False,
                "is_idle": bool(meta.idle_mask[idx].item()),
            })

        task_meta_info: List[Dict[str, Any]] = []
        for idx, item in enumerate(meta.candidate_items):
            slack = (
                max(-1.0, min(1.0, (item.deadline_time - sim.sim_time) / 30.0))
                if item.deadline_time is not None
                else 1.0
            )
            task_meta_info.append({
                "uid": item.item_uid,
                "item": item.item,
                "bay": meta.candidate_bays[idx],
                "wave": int(item.wave),
                "slack": float(slack),
                "dest": item.at_location,
                "avail": bool(meta.avail_mask[idx].item()),
            })

        station_ids = list(getattr(sim, "DELIVERY_STATIONS", ("cp1_start", "cp2_in")))
        station_queue_counts = [
            sum(1 for it in meta.candidate_items if it.at_location == sid)
            for sid in station_ids
        ]
        roadmap_count = int(data["roadmap"].x.size(0))

        snap = DecisionSnapshot(
            epoch_idx=self._epoch_idx,
            sim_time=float(sim.sim_time),
            dt_k=float(dt_k),
            decay_factor=decay_factor,
            pre_mem=pre_mem,
            post_mem=post_mem,
            spikes=spikes,
            mean_rate=float(mean_rate.item()),
            target_spike_rate=target_rate,
            homeo_loss=float(homeo_loss.item()),
            robot_ids=list(meta.robot_ids),
            task_uids=[it.item_uid for it in meta.candidate_items],
            task_items=[it.item for it in meta.candidate_items],
            candidate_bays=list(meta.candidate_bays),
            idle_mask=meta.idle_mask.detach().cpu(),
            avail_mask=meta.avail_mask.detach().cpu(),
            assign_logits=logits_cpu,
            assign_probs=probs_cpu,
            edge_attr=edge_attr_cpu,
            decode_order=decode_order,
            chosen=dict(chosen),
            is_spiking=is_spiking,
            lif_mem=lif_mem,
            enc_norms=enc_norms,
            dense_acts=dense_acts,
            station_ids=station_ids,
            station_queue_counts=station_queue_counts,
            robot_states_info=robot_states_info,
            task_meta_info=task_meta_info,
            roadmap_count=roadmap_count,
        )
        self._epoch_idx += 1
        self.history.append(snap)
        return snap

    @staticmethod
    def extract_weight_stats(model: nn.Module) -> Dict[str, Any]:
        """Slice pointer_mlp[0].weight into semantic blocks and summarize conv1/conv2."""
        stats: Dict[str, Any] = {
            "pointer_blocks": {},
            "conv_layers": {},
        }

        pointer_mlp = getattr(model, "pointer_mlp", None)
        if pointer_mlp is not None and len(pointer_mlp) > 0 and hasattr(pointer_mlp[0], "weight"):
            w = pointer_mlp[0].weight.detach().cpu()  # [64, 133]
            hidden_dim = getattr(model, "hidden_dim", (w.size(1) - 5) // 2)
            slices: Dict[str, Tuple[int, int]] = {
                "robot_rate": (0, hidden_dim),
                "task_rate": (hidden_dim, hidden_dim * 2),
            }
            for idx, feat_name in enumerate(EDGE_FEATURE_NAMES):
                col = hidden_dim * 2 + idx
                slices[feat_name] = (col, col + 1)

            for block_name, (c0, c1) in slices.items():
                blk = w[:, c0:c1]
                col_norms = blk.norm(dim=0)
                stats["pointer_blocks"][block_name] = {
                    "slice": (c0, c1),
                    "num_cols": c1 - c0,
                    "l2_norm": float(blk.norm().item()),
                    "mean_col_l2": float(col_norms.mean().item()),
                    "mean_abs": float(blk.abs().mean().item()),
                }

        for conv_name in ("conv1", "conv2"):
            conv = getattr(model, conv_name, None)
            if conv is None:
                continue
            weights = [
                p.detach().cpu().flatten()
                for n, p in conv.named_parameters()
                if "weight" in n and p.numel() > 0
            ]
            if not weights:
                continue
            flat = torch.cat(weights)
            hist_counts, hist_edges = torch.histogram(flat, bins=16)
            stats["conv_layers"][conv_name] = {
                "num_params": int(flat.numel()),
                "mean": float(flat.mean().item()),
                "std": float(flat.std(unbiased=False).item()),
                "abs_mean": float(flat.abs().mean().item()),
                "l2_norm": float(flat.norm().item()),
                "min": float(flat.min().item()),
                "max": float(flat.max().item()),
                "hist_counts": hist_counts.tolist(),
                "hist_edges": hist_edges.tolist(),
            }

        return stats


def _lerp_color(c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: float) -> str:
    t = max(0.0, min(1.0, t))
    r = int(c0[0] + (c1[0] - c0[0]) * t)
    g = int(c0[1] + (c1[1] - c0[1]) * t)
    b = int(c0[2] + (c1[2] - c0[2]) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


_TK_FRAME_BASE = tk.Frame if _HAS_TK else object


class SGNNInspectorPanel(_TK_FRAME_BASE):  # type: ignore[misc]
    """Modern Dark 5-tab live inspector widget for CT-SGNN decision epochs."""

    def __init__(
        self,
        parent: Any,
        probe: Optional[SGNNProbe] = None,
        **kwargs: Any,
    ) -> None:
        if not _HAS_TK:
            raise RuntimeError("SGNNInspectorPanel requires tkinter (desktop display).")
        kwargs.setdefault("bg", T.BG_CARD)
        kwargs.setdefault("bd", 0)
        super().__init__(parent, **kwargs)
        self.probe = probe
        self._live_mode: bool = True
        self._view_idx: int = -1  # index into probe.history when not live
        self._current_snapshot: Optional[DecisionSnapshot] = None
        self._selected_cell: Optional[Tuple[int, int]] = None
        self._matrix_rects: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}

        # Tab 5: Live Graph Diagram interactive state
        self._graph_substep_var = tk.StringVar(value="All Substeps (Mean)")
        self._graph_nodes: Dict[str, Dict[str, Any]] = {}
        self._graph_edges: List[Dict[str, Any]] = []
        self._graph_hovered_node: Optional[str] = None
        self._graph_hovered_edge: Optional[int] = None
        self._graph_pinned_node: Optional[str] = None
        self._graph_pinned_edge: Optional[int] = None
        self._graph_hover_xy: Tuple[float, float] = (0.0, 0.0)

        self._build_ui()

    def _build_ui(self) -> None:
        # History Scrubber Header Bar
        hdr = tk.Frame(self, bg=T.BG_CARD, padx=10, pady=8)
        hdr.pack(fill=tk.X)

        self.prev_btn = ttk.Button(hdr, text="< Prev", width=7, command=self._on_prev)
        self.prev_btn.pack(side=tk.LEFT, padx=(0, 4))

        self.next_btn = ttk.Button(hdr, text="Next >", width=7, command=self._on_next)
        self.next_btn.pack(side=tk.LEFT, padx=(0, 6))

        # Prominent glowing LIVE pill button
        self.live_btn = tk.Label(
            hdr,
            text="● LIVE",
            bg=T.ACCENT_EMERALD_BG,
            fg=T.ACCENT_EMERALD,
            font=T.font_mono(9, "bold"),
            padx=10,
            pady=4,
            highlightbackground=T.ACCENT_EMERALD,
            highlightthickness=1,
            cursor="hand2",
        )
        self.live_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.live_btn.bind("<Button-1>", lambda _e: self._on_live())

        self.epoch_lbl = tk.Label(
            hdr,
            text="No epochs captured",
            bg=T.BG_CARD,
            fg=T.TEXT_MUTED,
            font=T.font_mono(9, "bold"),
            anchor=tk.W,
        )
        self.epoch_lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)

        tk.Frame(self, bg=T.BORDER, height=1).pack(fill=tk.X)

        # Modern Flat Dark Notebook with 5 Tabs
        self.notebook = T.DarkNotebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind_tab_change(self._on_tab_selected)

        self._build_spike_tab()
        self._build_membrane_tab()
        self._build_matrix_tab()
        self._build_weights_tab()
        self._build_graph_tab()

    def _on_tab_selected(self, tab_idx: int) -> None:
        if tab_idx == 3:
            self.refresh_weights()
        elif self._current_snapshot is not None:
            if tab_idx == 0:
                self._draw_spike_tab(self._current_snapshot)
            elif tab_idx == 1:
                self._draw_membrane_tab(self._current_snapshot)
            elif tab_idx == 2:
                self._draw_matrix_tab(self._current_snapshot)
            elif tab_idx == 4:
                self._draw_graph_tab(self._current_snapshot)

    def _update_live_pill(self) -> None:
        if self._live_mode:
            self.live_btn.configure(
                text="● LIVE",
                bg=T.ACCENT_EMERALD_BG,
                fg=T.ACCENT_EMERALD,
                highlightbackground=T.ACCENT_EMERALD,
            )
        else:
            self.live_btn.configure(
                text="○ HIST",
                bg=T.BG_INPUT,
                fg=T.TEXT_MUTED,
                highlightbackground=T.BORDER,
            )

    def _build_spike_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=T.BG_CANVAS)
        self.notebook.add(tab, text="1. Spikes")

        bar = tk.Frame(tab, bg=T.BG_CARD, padx=10, pady=6)
        bar.pack(fill=tk.X)
        self.spike_info_lbl = tk.Label(
            bar,
            text="mean_rate: --  |  target S*: 0.15  |  homeo_loss: --",
            bg=T.BG_CARD,
            fg=T.TEXT_PRIMARY,
            font=T.font_mono(9),
            anchor=tk.W,
        )
        self.spike_info_lbl.pack(fill=tk.X)
        tk.Frame(tab, bg=T.BORDER, height=1).pack(fill=tk.X)

        self.spike_canvas = tk.Canvas(tab, bg=T.BG_CANVAS, highlightthickness=0)
        self.spike_canvas.pack(fill=tk.BOTH, expand=True)
        self.spike_canvas.bind(
            "<Configure>",
            lambda _e: self._draw_spike_tab(self._current_snapshot) if self._current_snapshot else None,
        )

    def _build_membrane_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=T.BG_CANVAS)
        self.notebook.add(tab, text="2. CT-Membrane")

        bar = tk.Frame(tab, bg=T.BG_CARD, padx=10, pady=6)
        bar.pack(fill=tk.X)
        self.mem_info_lbl = tk.Label(
            bar,
            text="dt_k: -- s  |  decay exp(-dt_k/tau): --",
            bg=T.BG_CARD,
            fg=T.TEXT_PRIMARY,
            font=T.font_mono(9),
            anchor=tk.W,
        )
        self.mem_info_lbl.pack(fill=tk.X)
        tk.Frame(tab, bg=T.BORDER, height=1).pack(fill=tk.X)

        self.mem_canvas = tk.Canvas(tab, bg=T.BG_CANVAS, highlightthickness=0)
        self.mem_canvas.pack(fill=tk.BOTH, expand=True)
        self.mem_canvas.bind(
            "<Configure>",
            lambda _e: self._draw_membrane_tab(self._current_snapshot) if self._current_snapshot else None,
        )

    def _build_matrix_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=T.BG_CANVAS)
        self.notebook.add(tab, text="3. Matrix")

        self.matrix_canvas = tk.Canvas(tab, bg=T.BG_CANVAS, highlightthickness=0)
        self.matrix_canvas.pack(fill=tk.BOTH, expand=True)
        self.matrix_canvas.bind("<Motion>", self._on_matrix_hover)
        self.matrix_canvas.bind("<Button-1>", self._on_matrix_click)
        self.matrix_canvas.bind(
            "<Configure>",
            lambda _e: self._draw_matrix_tab(self._current_snapshot) if self._current_snapshot else None,
        )

        tk.Frame(tab, bg=T.BORDER, height=1).pack(fill=tk.X)
        status_bar = tk.Frame(tab, bg=T.BG_CARD, padx=10, pady=7)
        status_bar.pack(fill=tk.X)
        self.cell_detail_lbl = tk.Label(
            status_bar,
            text="Hover or click a (robot, task) cell to inspect 5D edge features & logit.",
            bg=T.BG_CARD,
            fg=T.TEXT_MUTED,
            font=T.font_mono(9),
            justify=tk.LEFT,
            anchor=tk.W,
        )
        self.cell_detail_lbl.pack(fill=tk.X)

    def _build_weights_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=T.BG_CANVAS)
        self.notebook.add(tab, text="4. Weights")

        top = tk.Frame(tab, bg=T.BG_CARD, padx=10, pady=6)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="pointer_mlp[0] & conv1/conv2 Sensitivity",
            bg=T.BG_CARD,
            fg=T.TEXT_PRIMARY,
            font=T.font_mono(9, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Button(top, text="Refresh", width=8, command=self.refresh_weights).pack(side=tk.RIGHT)
        tk.Frame(tab, bg=T.BORDER, height=1).pack(fill=tk.X)

        self.weights_canvas = tk.Canvas(tab, bg=T.BG_CANVAS, highlightthickness=0)
        self.weights_canvas.pack(fill=tk.BOTH, expand=True)
        self.weights_canvas.bind("<Configure>", lambda _e: self.refresh_weights())

    # ------------------------------------------------------------------
    # History Scrubber Controls
    # ------------------------------------------------------------------
    def set_probe(self, probe: SGNNProbe) -> None:
        self.probe = probe
        self._live_mode = True
        self._view_idx = -1
        self._current_snapshot = None
        self._update_live_pill()
        self.refresh_weights()

    def _history_list(self) -> List[DecisionSnapshot]:
        if self.probe is None:
            return []
        return list(self.probe.history)

    def _on_prev(self) -> None:
        hist = self._history_list()
        if not hist:
            return
        if self._live_mode:
            self._live_mode = False
            self._view_idx = max(0, len(hist) - 2)
        else:
            self._view_idx = max(0, self._view_idx - 1)
        self._update_live_pill()
        self._render_snapshot(hist[self._view_idx])

    def _on_next(self) -> None:
        hist = self._history_list()
        if not hist:
            return
        if self._live_mode:
            return
        self._view_idx += 1
        if self._view_idx >= len(hist) - 1:
            self._live_mode = True
            self._view_idx = len(hist) - 1
        self._update_live_pill()
        self._render_snapshot(hist[self._view_idx])

    def _on_live(self) -> None:
        self._live_mode = True
        self._update_live_pill()
        hist = self._history_list()
        if hist:
            self._view_idx = len(hist) - 1
            self._render_snapshot(hist[-1])

    def reset_view(self) -> None:
        """Clear displayed snapshot on simulation reset."""
        self._live_mode = True
        self._view_idx = -1
        self._current_snapshot = None
        self._selected_cell = None
        self._graph_hovered_node = None
        self._graph_hovered_edge = None
        self._graph_pinned_node = None
        self._graph_pinned_edge = None
        self._graph_nodes.clear()
        self._graph_edges.clear()
        self._update_live_pill()
        self.epoch_lbl.config(text="Waiting for decision epoch...", fg=T.TEXT_MUTED)
        for cv in (self.spike_canvas, self.mem_canvas, self.matrix_canvas, self.graph_canvas):
            cv.delete("all")

    def update_snapshot(self, snapshot: Optional[DecisionSnapshot]) -> None:
        """Called when a new decision epoch occurs."""
        if snapshot is None:
            return
        if self._live_mode:
            self._render_snapshot(snapshot)
        else:
            self._update_header(self._current_snapshot or snapshot)

    def _update_header(self, snap: DecisionSnapshot) -> None:
        hist = self._history_list()
        total = len(hist)
        pos = total if self._live_mode else min(total, self._view_idx + 1)
        self.epoch_lbl.config(
            text=f"#{snap.epoch_idx} ({pos}/{total}) | t={snap.sim_time:.1f}s | dt={snap.dt_k:.2f}s",
            fg=T.TEXT_PRIMARY,
        )

    def _render_snapshot(self, snap: DecisionSnapshot) -> None:
        self._current_snapshot = snap
        self._update_header(snap)
        self._draw_spike_tab(snap)
        self._draw_membrane_tab(snap)
        self._draw_matrix_tab(snap)
        self._draw_graph_tab(snap)

    # ------------------------------------------------------------------
    # Tab 1: Spike Raster & Homeostasis
    # ------------------------------------------------------------------
    def _draw_spike_tab(self, snap: DecisionSnapshot) -> None:
        cv = self.spike_canvas
        cv.delete("all")
        w = max(360, cv.winfo_width() or 540)
        h = max(300, cv.winfo_height() or 520)

        self.spike_info_lbl.config(
            text=(
                f"mean_rate: {snap.mean_rate:.4f}   |   "
                f"target S*: {snap.target_spike_rate:.2f}   |   "
                f"homeo_loss: {snap.homeo_loss:.6f}"
            )
        )

        if not snap.spikes:
            cv.create_text(
                w * 0.5,
                h * 0.5,
                text="No LIF spiking layers (DenseGNNOrchestratorNet active).",
                fill=T.TEXT_MUTED,
                font=T.font_mono(10),
            )
            return

        hm_top = 18
        hm_bottom = int(h * 0.62)
        pad_l = 84
        pad_r = 16
        gap = 28

        robot_spk = snap.spikes.get("lif2_robot")
        task_spk = snap.spikes.get("lif2_task")

        avail_h = max(90, hm_bottom - hm_top - gap)
        r_h = int(avail_h * 0.42)

        if robot_spk is not None:
            self._draw_spike_heatmap(
                cv,
                robot_spk.mean(dim=0),
                title="LIF2 ROBOT  (4-substep mean rate across 64 channels)",
                row_labels=[f"R{rid}" for rid in snap.robot_ids],
                x0=pad_l,
                y0=hm_top + 16,
                x1=w - pad_r,
                y1=hm_top + r_h,
            )
        if task_spk is not None:
            t_labels = [
                (it.capitalize()[:8] + ".." if len(it) > 8 else it.capitalize())
                for it in snap.task_items
            ]
            self._draw_spike_heatmap(
                cv,
                task_spk.mean(dim=0),
                title="LIF2 TASK  (4-substep mean rate across 64 channels)",
                row_labels=t_labels,
                x0=pad_l,
                y0=hm_top + r_h + gap,
                x1=w - pad_r,
                y1=hm_bottom,
            )

        # Bottom: Rolling mean_rate line plot
        plot_y0 = hm_bottom + 30
        plot_y1 = h - 24
        plot_x0 = pad_l
        plot_x1 = w - pad_r
        cv.create_text(
            plot_x0,
            plot_y0 - 14,
            text="MEAN FIRING RATE HISTORY  vs  TARGET S*",
            fill=T.TEXT_MUTED,
            anchor=tk.W,
            font=T.font_sans(9, "bold"),
        )
        cv.create_rectangle(
            plot_x0, plot_y0, plot_x1, plot_y1, outline=T.BORDER, fill=T.BG_CARD, width=1
        )

        hist = self._history_list()
        rates = [s.mean_rate for s in hist] or [snap.mean_rate]
        y_max = max(0.35, snap.target_spike_rate * 1.6, max(rates) * 1.15)

        # Horizontal grid lines
        for frac in (0.25, 0.5, 0.75):
            gy = plot_y1 - frac * (plot_y1 - plot_y0)
            cv.create_line(plot_x0 + 1, gy, plot_x1 - 1, gy, fill=T.GRID_LINE, width=1)

        # Reference line at target S*
        ref_y = plot_y1 - (snap.target_spike_rate / y_max) * (plot_y1 - plot_y0)
        cv.create_line(
            plot_x0, ref_y, plot_x1, ref_y, fill=T.ACCENT_AMBER, dash=(5, 4), width=1.5
        )
        cv.create_text(
            plot_x0 - 8,
            ref_y,
            text=f"S*={snap.target_spike_rate:.2f}",
            fill=T.ACCENT_AMBER,
            anchor=tk.E,
            font=T.font_mono(8, "bold"),
        )

        if len(rates) >= 2:
            pts: List[float] = []
            for idx, r in enumerate(rates):
                px = plot_x0 + (idx / max(1, len(rates) - 1)) * (plot_x1 - plot_x0)
                py = plot_y1 - min(1.0, max(0.0, r / y_max)) * (plot_y1 - plot_y0)
                pts.extend([px, py])
            cv.create_line(*pts, fill=T.ACCENT_EMERALD, width=2.2)
            # Latest point dot
            cv.create_oval(
                pts[-2] - 3.5, pts[-1] - 3.5, pts[-2] + 3.5, pts[-1] + 3.5,
                fill=T.ACCENT_EMERALD, outline=T.TEXT_PRIMARY, width=1,
            )
        elif len(rates) == 1:
            py = plot_y1 - min(1.0, max(0.0, rates[0] / y_max)) * (plot_y1 - plot_y0)
            cv.create_oval(
                plot_x0 + 6, py - 4, plot_x0 + 14, py + 4,
                fill=T.ACCENT_EMERALD, outline=T.TEXT_PRIMARY, width=1,
            )

    def _draw_spike_heatmap(
        self,
        cv: tk.Canvas,
        rates: torch.Tensor,
        title: str,
        row_labels: List[str],
        x0: float,
        y0: float,
        x1: float,
        y1: float,
    ) -> None:
        cv.create_text(
            x0, y0 - 11, text=title, fill=T.TEXT_MUTED, anchor=tk.W, font=T.font_sans(9, "bold")
        )
        n_rows, n_cols = rates.shape
        if n_rows == 0 or n_cols == 0:
            return
        cw = (x1 - x0) / n_cols
        ch = (y1 - y0) / n_rows
        vals = rates.tolist()
        c_low = (22, 27, 34)
        c_high = (56, 189, 248)  # Cyan-Blue
        for r in range(n_rows):
            ry0 = y0 + r * ch
            ry1 = ry0 + ch
            if r < len(row_labels):
                cv.create_text(
                    x0 - 8,
                    (ry0 + ry1) * 0.5,
                    text=row_labels[r],
                    fill=T.TEXT_PRIMARY,
                    anchor=tk.E,
                    font=T.font_mono(9),
                )
            for c in range(n_cols):
                v = float(vals[r][c])
                col = _lerp_color(c_low, c_high, v)
                cx0 = x0 + c * cw
                cv.create_rectangle(cx0, ry0, cx0 + cw, ry1, fill=col, outline="")
        cv.create_rectangle(x0, y0, x1, y1, outline=T.BORDER, width=1)

    # ------------------------------------------------------------------
    # Tab 2: CT-Membrane Monitor
    # ------------------------------------------------------------------
    def _draw_membrane_tab(self, snap: DecisionSnapshot) -> None:
        cv = self.mem_canvas
        cv.delete("all")
        w = max(360, cv.winfo_width() or 540)
        h = max(300, cv.winfo_height() or 520)

        self.mem_info_lbl.config(
            text=f"dt_k: {snap.dt_k:.3f} s   |   decay exp(-dt_k/5.0): {snap.decay_factor:.4f}"
        )

        if not snap.post_mem:
            cv.create_text(
                w * 0.5,
                h * 0.5,
                text="No persistent CT membranes (DenseGNNOrchestratorNet active).",
                fill=T.TEXT_MUTED,
                font=T.font_mono(10),
            )
            return

        pad_l, pad_r, pad_t = 114, 20, 32
        bar_bottom = int(h * 0.50)

        pre_l2 = [float(snap.pre_mem[k].norm().item()) if k in snap.pre_mem else 0.0 for k in MEMBRANE_NAMES]
        post_l2 = [float(snap.post_mem[k].norm().item()) if k in snap.post_mem else 0.0 for k in MEMBRANE_NAMES]
        post_abs = [float(snap.post_mem[k].abs().mean().item()) if k in snap.post_mem else 0.0 for k in MEMBRANE_NAMES]
        max_v = max(1e-3, max(pre_l2 + post_l2) * 1.15)

        cv.create_text(
            pad_l,
            14,
            text="MEMBRANE L2 NORM  (Blue: Pre | Green: Post)",
            fill=T.TEXT_MUTED,
            anchor=tk.W,
            font=T.font_sans(9, "bold"),
        )

        row_h = (bar_bottom - pad_t) / len(MEMBRANE_NAMES)
        bar_w_max = max(60, w - pad_l - pad_r - 155)
        for i, name in enumerate(MEMBRANE_NAMES):
            ry = pad_t + i * row_h
            cv.create_text(
                pad_l - 8,
                ry + row_h * 0.45,
                text=name,
                fill=T.TEXT_PRIMARY,
                anchor=tk.E,
                font=T.font_mono(9),
            )
            bh = max(8, row_h * 0.28)
            w_pre = (pre_l2[i] / max_v) * bar_w_max
            w_post = (post_l2[i] / max_v) * bar_w_max
            # Track backgrounds
            cv.create_rectangle(pad_l, ry + 5, pad_l + bar_w_max, ry + 5 + bh, fill=T.BG_INPUT, outline="")
            cv.create_rectangle(pad_l, ry + 8 + bh, pad_l + bar_w_max, ry + 8 + 2 * bh, fill=T.BG_INPUT, outline="")
            # Active bars
            cv.create_rectangle(pad_l, ry + 5, pad_l + w_pre, ry + 5 + bh, fill=T.ACCENT_BLUE, outline="")
            cv.create_rectangle(pad_l, ry + 8 + bh, pad_l + w_post, ry + 8 + 2 * bh, fill=T.ACCENT_EMERALD, outline="")
            cv.create_text(
                pad_l + bar_w_max + 8,
                ry + row_h * 0.45,
                text=f"L2={post_l2[i]:.1f} |m|={post_abs[i]:.2f}",
                fill=T.TEXT_MUTED,
                anchor=tk.W,
                font=T.font_mono(8),
            )

        # Bottom half: Sparkline of post_mem L2 norms over history
        sp_top = bar_bottom + 32
        sp_bottom = h - 24
        sp_left = pad_l
        sp_right = w - pad_r
        cv.create_text(
            sp_left,
            sp_top - 14,
            text="MEMBRANE L2 HISTORY",
            fill=T.TEXT_MUTED,
            anchor=tk.W,
            font=T.font_sans(9, "bold"),
        )
        cv.create_rectangle(
            sp_left, sp_top, sp_right, sp_bottom, outline=T.BORDER, fill=T.BG_CARD, width=1
        )

        hist = self._history_list() or [snap]
        colors = (T.ACCENT_CORAL, T.ACCENT_CYAN, T.ACCENT_EMERALD, T.ACCENT_AMBER)
        series: Dict[str, List[float]] = {k: [] for k in MEMBRANE_NAMES}
        g_max = 1e-3
        for s in hist:
            for k in MEMBRANE_NAMES:
                v = float(s.post_mem[k].norm().item()) if k in s.post_mem else 0.0
                series[k].append(v)
                g_max = max(g_max, v)

        if len(hist) >= 2:
            for k, col in zip(MEMBRANE_NAMES, colors):
                pts: List[float] = []
                for idx, val in enumerate(series[k]):
                    px = sp_left + (idx / (len(hist) - 1)) * (sp_right - sp_left)
                    py = sp_bottom - (val / (g_max * 1.15)) * (sp_bottom - sp_top - 22)
                    pts.extend([px, py])
                cv.create_line(*pts, fill=col, width=2.0)

        # Legend inside sparkline header
        leg_step = max(84, (sp_right - sp_left - 12) / len(MEMBRANE_NAMES))
        for idx_m, (k, col) in enumerate(zip(MEMBRANE_NAMES, colors)):
            lx = sp_left + 8 + idx_m * leg_step
            short_k = k.replace("station", "st").replace("robot", "rob")
            cv.create_rectangle(lx, sp_top + 10, lx + 8, sp_top + 16, fill=col, outline="")
            cv.create_text(
                lx + 12, sp_top + 13, text=short_k, fill=T.TEXT_PRIMARY, anchor=tk.W, font=T.font_mono(8)
            )

    # ------------------------------------------------------------------
    # Tab 3: Live Decision Matrix
    # ------------------------------------------------------------------
    def _draw_matrix_tab(self, snap: DecisionSnapshot) -> None:
        cv = self.matrix_canvas
        cv.delete("all")
        self._matrix_rects.clear()

        w = max(360, cv.winfo_width() or 540)
        h = max(280, cv.winfo_height() or 460)

        n_r, n_cols = snap.assign_probs.shape
        n_t = n_cols - 1
        if n_r == 0 or n_cols == 0:
            return

        pad_l = 96
        pad_t = 48
        pad_r = 14
        pad_b = 18
        cell_w = max(40, (w - pad_l - pad_r) / n_cols)
        cell_h = max(34, min(56, (h - pad_t - pad_b) / n_r))

        rank_map = {r_idx: rank + 1 for rank, r_idx in enumerate(snap.decode_order)}

        # Column headers
        for j in range(n_cols):
            cx = pad_l + (j + 0.5) * cell_w
            if j < n_t:
                avail = bool(snap.avail_mask[j].item())
                raw_lbl = snap.task_items[j].capitalize()
                lbl = raw_lbl[:5] if len(raw_lbl) > 5 else raw_lbl
                col = T.TEXT_PRIMARY if avail else T.TEXT_DISABLED
            else:
                lbl = "NO_OP"
                col = T.ACCENT_AMBER
            cv.create_text(cx, pad_t - 18, text=lbl, fill=col, font=T.font_mono(8, "bold"))

        # Rows & cells
        probs = snap.assign_probs.tolist()
        for i in range(n_r):
            ry0 = pad_t + i * cell_h
            ry1 = ry0 + cell_h
            is_idle = bool(snap.idle_mask[i].item())
            rank = rank_map.get(i, i + 1)
            r_lbl = f"#{rank} R{snap.robot_ids[i]}" + ("" if is_idle else " [B]")
            cv.create_text(
                pad_l - 10,
                (ry0 + ry1) * 0.5,
                text=r_lbl,
                fill=T.TEXT_PRIMARY if is_idle else T.TEXT_DISABLED,
                anchor=tk.E,
                font=T.font_mono(9, "bold" if is_idle else "normal"),
            )

            for j in range(n_cols):
                cx0 = pad_l + j * cell_w
                cx1 = cx0 + cell_w
                p = float(probs[i][j])
                is_task_avail = True if j == n_t else bool(snap.avail_mask[j].item())
                active_cell = is_idle and is_task_avail

                if active_cell:
                    fill_col = _lerp_color((22, 27, 34), (14, 116, 144), min(1.0, p * 1.6))
                else:
                    fill_col = T.BG_APP

                is_chosen = snap.chosen.get(i) == j
                is_selected = self._selected_cell == (i, j)
                outline_col = (
                    T.ACCENT_CORAL if is_chosen else (T.ACCENT_CYAN if is_selected else T.BORDER)
                )
                outline_w = 2.5 if is_chosen else (2.0 if is_selected else 1.0)

                cv.create_rectangle(
                    cx0 + 2, ry0 + 2, cx1 - 2, ry1 - 2,
                    fill=fill_col, outline=outline_col, width=outline_w
                )
                txt_col = T.TEXT_PRIMARY if active_cell else T.TEXT_DISABLED
                cv.create_text(
                    (cx0 + cx1) * 0.5,
                    (ry0 + ry1) * 0.5,
                    text=f"{p:.2f}",
                    fill=txt_col,
                    font=T.font_mono(9, "bold" if is_chosen else "normal"),
                )
                self._matrix_rects[(i, j)] = (cx0, ry0, cx1, ry1)

        if self._selected_cell is not None:
            self._show_cell_detail(snap, *self._selected_cell)

    def _hit_test_cell(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        for cell, (x0, y0, x1, y1) in self._matrix_rects.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                return cell
        return None

    def _on_matrix_hover(self, event: tk.Event) -> None:
        if self._current_snapshot is None:
            return
        cell = self._hit_test_cell(event.x, event.y)
        if cell is not None:
            self._show_cell_detail(self._current_snapshot, *cell)

    def _on_matrix_click(self, event: tk.Event) -> None:
        if self._current_snapshot is None:
            return
        cell = self._hit_test_cell(event.x, event.y)
        if cell is not None:
            self._selected_cell = cell
            self._draw_matrix_tab(self._current_snapshot)

    def _show_cell_detail(self, snap: DecisionSnapshot, i: int, j: int) -> None:
        n_r, n_cols = snap.assign_probs.shape
        n_t = n_cols - 1
        if not (0 <= i < n_r and 0 <= j < n_cols):
            return
        rid = snap.robot_ids[i]
        idle_s = "IDLE" if bool(snap.idle_mask[i].item()) else "BUSY"
        logit = float(snap.assign_logits[i, j].item())
        prob = float(snap.assign_probs[i, j].item())

        if j == n_t:
            self.cell_detail_lbl.config(
                text=f"Cell (R{rid} [{idle_s}], NO_OP)  |  logit={logit:+.3f}  prob={prob:.3f}",
                fg=T.TEXT_PRIMARY,
            )
            return

        avail_s = "AVAIL" if bool(snap.avail_mask[j].item()) else "UNAVAIL"
        ef = snap.edge_attr[i, j].tolist()
        self.cell_detail_lbl.config(
            text=(
                f"Cell (R{rid} [{idle_s}], {snap.task_items[j].capitalize()} @ {snap.candidate_bays[j]} [{avail_s}])\n"
                f"logit={logit:+.3f}  prob={prob:.3f}  |  "
                f"d_rb={ef[0]:.3f}  d_bi={ef[1]:.3f}  dc_load={ef[2]:.2f}  "
                f"slack={ef[3]:+.2f}  soc_after={ef[4]:.3f}"
            ),
            fg=T.TEXT_PRIMARY,
        )

    # ------------------------------------------------------------------
    # Tab 4: Weight & Feature Sensitivity
    # ------------------------------------------------------------------
    def refresh_weights(self) -> None:
        cv = self.weights_canvas
        cv.delete("all")
        w = max(360, cv.winfo_width() or 540)
        h = max(300, cv.winfo_height() or 520)

        if self.probe is None or self.probe._hooked_model is None:
            cv.create_text(
                w * 0.5,
                h * 0.5,
                text="No model attached to SGNNProbe.",
                fill=T.TEXT_MUTED,
                font=T.font_mono(10),
            )
            return

        stats = SGNNProbe.extract_weight_stats(self.probe._hooked_model)
        blocks = stats.get("pointer_blocks", {})
        conv_layers = stats.get("conv_layers", {})

        pad_l, pad_r, pad_t = 132, 16, 32
        bar_bottom = int(h * 0.54)

        cv.create_text(
            pad_l,
            14,
            text="POINTER_MLP[0] INPUT SENSITIVITY  (mean col L2)",
            fill=T.TEXT_MUTED,
            anchor=tk.W,
            font=T.font_sans(9, "bold"),
        )

        if blocks:
            names = list(blocks.keys())
            vals = [blocks[n]["mean_col_l2"] for n in names]
            l2s = [blocks[n]["l2_norm"] for n in names]
            max_v = max(1e-4, max(vals) * 1.15)
            row_h = (bar_bottom - pad_t) / len(names)
            bar_w_max = max(60, w - pad_l - pad_r - 138)

            for idx, (name, val, l2) in enumerate(zip(names, vals, l2s)):
                ry = pad_t + idx * row_h
                col = T.ACCENT_CYAN if name in ("robot_rate", "task_rate") else T.ACCENT_BLUE
                bw = (val / max_v) * bar_w_max
                cv.create_text(
                    pad_l - 8,
                    ry + row_h * 0.5,
                    text=name,
                    fill=T.TEXT_PRIMARY,
                    anchor=tk.E,
                    font=T.font_mono(9),
                )
                cv.create_rectangle(
                    pad_l, ry + 4, pad_l + bar_w_max, ry + max(10, row_h - 5),
                    fill=T.BG_INPUT, outline=""
                )
                cv.create_rectangle(
                    pad_l, ry + 4, pad_l + bw, ry + max(10, row_h - 5),
                    fill=col, outline=""
                )
                cv.create_text(
                    pad_l + bar_w_max + 8,
                    ry + row_h * 0.5,
                    text=f"{val:.3f} (L2 {l2:.1f})",
                    fill=T.TEXT_MUTED,
                    anchor=tk.W,
                    font=T.font_mono(8),
                )

        # Bottom: conv1 and conv2 histograms
        hist_top = bar_bottom + 30
        hist_bottom = h - 22
        half_w = (w - 40) / 2
        for idx, conv_name in enumerate(("conv1", "conv2")):
            info = conv_layers.get(conv_name)
            hx0 = 14 + idx * (half_w + 12)
            hx1 = hx0 + half_w
            cv.create_rectangle(
                hx0, hist_top, hx1, hist_bottom, outline=T.BORDER, fill=T.BG_CARD, width=1
            )
            if not info:
                continue
            cv.create_text(
                hx0 + 4,
                hist_top - 14,
                text=f"{conv_name.upper()}  (std={info['std']:.3f}, L2={info['l2_norm']:.1f})",
                fill=T.TEXT_MUTED,
                anchor=tk.W,
                font=T.font_sans(9, "bold"),
            )
            counts = info["hist_counts"]
            max_c = max(1, max(counts))
            bw = (hx1 - hx0 - 12) / len(counts)
            for bi, cnt in enumerate(counts):
                bx0 = hx0 + 6 + bi * bw
                bh = (cnt / max_c) * (hist_bottom - hist_top - 16)
                cv.create_rectangle(
                    bx0, hist_bottom - 4 - bh, bx0 + bw - 2, hist_bottom - 4,
                    fill=T.ACCENT_VIOLET if idx == 0 else T.ACCENT_AMBER,
                    outline="",
                )

    # ------------------------------------------------------------------
    # Tab 5: Live Graph Diagram (Interactive Schematic View)
    # ------------------------------------------------------------------
    def _build_graph_tab(self) -> None:
        tab = tk.Frame(self.notebook, bg=T.BG_CANVAS)
        self.notebook.add(tab, text="5. Live Graph")

        top = tk.Frame(tab, bg=T.BG_CARD, padx=10, pady=6)
        top.pack(fill=tk.X)

        tk.Label(
            top, text="Substep:", bg=T.BG_CARD, fg=T.TEXT_MUTED, font=T.font_sans(9, "bold")
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.graph_substep_combo = ttk.Combobox(
            top,
            textvariable=self._graph_substep_var,
            values=["All Substeps (Mean)", "Substep 1", "Substep 2", "Substep 3", "Substep 4"],
            state="readonly",
            width=19,
        )
        self.graph_substep_combo.pack(side=tk.LEFT, padx=(0, 10))
        self.graph_substep_combo.bind("<<ComboboxSelected>>", self._on_graph_substep_change)

        # High-contrast edge legend on right
        leg = tk.Frame(top, bg=T.BG_CARD)
        leg.pack(side=tk.RIGHT)
        for sym, txt, fg_c in (
            ("==", "Chosen", T.ACCENT_CORAL),
            ("--", "Masked", T.ACCENT_AMBER),
            ("--", "Msg-Pass", T.TEXT_MUTED),
        ):
            tk.Label(
                leg, text=sym, bg=T.BG_CARD, fg=fg_c, font=T.font_mono(9, "bold")
            ).pack(side=tk.LEFT, padx=(6, 2))
            tk.Label(
                leg, text=txt, bg=T.BG_CARD, fg=T.TEXT_PRIMARY, font=T.font_sans(9)
            ).pack(side=tk.LEFT, padx=(0, 4))

        tk.Frame(tab, bg=T.BORDER, height=1).pack(fill=tk.X)

        self.graph_canvas = tk.Canvas(tab, bg=T.BG_CANVAS, highlightthickness=0)
        self.graph_canvas.pack(fill=tk.BOTH, expand=True)
        self.graph_canvas.bind("<Motion>", self._on_graph_hover)
        self.graph_canvas.bind("<Button-1>", self._on_graph_click)
        self.graph_canvas.bind("<Leave>", self._on_graph_leave)
        self.graph_canvas.bind("<Configure>", self._on_graph_resize)

        tk.Frame(tab, bg=T.BORDER, height=1).pack(fill=tk.X)
        status_bar = tk.Frame(tab, bg=T.BG_CARD, padx=10, pady=4, height=30)
        status_bar.pack(fill=tk.X)
        status_bar.pack_propagate(False)
        self.graph_detail_lbl = tk.Label(
            status_bar,
            text="Hover or click a neuron or (Robot -> Task) edge to inspect.",
            bg=T.BG_CARD,
            fg=T.TEXT_MUTED,
            font=T.font_mono(9),
            justify=tk.LEFT,
            anchor=tk.W,
            width=1,
        )
        self.graph_detail_lbl.pack(fill=tk.BOTH, expand=True)

    def _on_graph_substep_change(self, _event: tk.Event) -> None:
        if self._current_snapshot is not None:
            self._draw_graph_tab(self._current_snapshot)

    def _on_graph_resize(self, _event: tk.Event) -> None:
        if self._current_snapshot is not None:
            self._draw_graph_tab(self._current_snapshot)

    def _selected_substep_index(self) -> Optional[int]:
        val = self._graph_substep_var.get()
        if val.startswith("Substep "):
            try:
                return int(val.split()[-1]) - 1
            except ValueError:
                return None
        return None

    @staticmethod
    def _compute_decoder_statuses(snap: DecisionSnapshot) -> Dict[Tuple[int, int], str]:
        """Reconstruct exact decode_assignments() status for each (r_idx, t_idx)."""
        n_r = len(snap.robot_ids)
        n_t = len(snap.task_uids)
        statuses: Dict[Tuple[int, int], str] = {}
        taken = (~snap.avail_mask).clone()

        for r_idx in snap.decode_order:
            if not bool(snap.idle_mask[r_idx].item()):
                for t_idx in range(n_t):
                    statuses[(r_idx, t_idx)] = "BUSY_ROBOT"
                continue
            for t_idx in range(n_t):
                if snap.chosen.get(r_idx) == t_idx:
                    statuses[(r_idx, t_idx)] = "CHOSEN"
                elif bool(taken[t_idx].item()):
                    statuses[(r_idx, t_idx)] = "MASKED_TAKEN"
                else:
                    statuses[(r_idx, t_idx)] = "UNSELECTED"
            chosen_t = snap.chosen.get(r_idx)
            if chosen_t is not None and 0 <= chosen_t < n_t:
                taken[chosen_t] = True

        for r_idx in range(n_r):
            for t_idx in range(n_t):
                statuses.setdefault((r_idx, t_idx), "UNSELECTED")
        return statuses

    def _get_node_dynamics(
        self,
        snap: DecisionSnapshot,
        layer: int,
        ntype: str,
        idx: Optional[int],
    ) -> Dict[str, Any]:
        """Extract firing rate, 4-substep profile, active channels, and membrane norms."""
        sub_idx = self._selected_substep_index()
        if not snap.is_spiking:
            act_t = snap.dense_acts.get(f"layer{layer}_{ntype}")
            if act_t is not None:
                vec = act_t.mean(dim=0) if idx is None else act_t[idx]
                mag = float(vec.abs().mean().item())
                active_ch = int((vec > 0.05).sum().item())
                norm_v = float(vec.norm().item())
            else:
                mag, active_ch, norm_v = 0.0, 0, 0.0
            return {
                "rate": min(1.0, mag),
                "sub_rates": [min(1.0, mag)] * 4,
                "sub_counts": [active_ch] * 4,
                "active_ch": active_ch,
                "u_pre": None,
                "u_decayed": None,
                "u_post": norm_v,
            }

        lif_name = f"lif{layer}_{ntype}"
        spk = snap.spikes.get(lif_name)
        mem = snap.lif_mem.get(lif_name)

        if spk is not None:
            # spk: [T_sub, N_nodes, 64]
            s_node = spk.mean(dim=1) if idx is None else spk[:, idx, :]  # [T_sub, 64]
            sub_rates = [float(s_node[s].mean().item()) for s in range(s_node.size(0))]
            sub_counts = [int((s_node[s] > 0.5).sum().item()) for s in range(s_node.size(0))]
            if sub_idx is not None and 0 <= sub_idx < s_node.size(0):
                rate = sub_rates[sub_idx]
                active_ch = sub_counts[sub_idx]
            else:
                rate = float(s_node.mean().item())
                active_ch = int((s_node.sum(dim=0) > 0.5).sum().item())
        else:
            rate, sub_rates, sub_counts, active_ch = 0.0, [0.0] * 4, [0] * 4, 0

        is_persistent = ntype in ("robot", "station")
        u_pre: Optional[float] = 0.0
        u_decayed: Optional[float] = 0.0
        u_post: Optional[float] = 0.0

        if is_persistent:
            mem_key = f"mem{layer}_{ntype}"
            pre_t = snap.pre_mem.get(mem_key)
            post_t = snap.post_mem.get(mem_key)
            if pre_t is not None:
                p_vec = pre_t.mean(dim=0) if idx is None else pre_t[idx]
                u_pre = float(p_vec.norm().item())
                u_decayed = u_pre * snap.decay_factor
            if sub_idx is not None and mem is not None and 0 <= sub_idx < mem.size(0):
                m_vec = mem[sub_idx].mean(dim=0) if idx is None else mem[sub_idx, idx]
                u_post = float(m_vec.norm().item())
            elif post_t is not None:
                m_vec = post_t.mean(dim=0) if idx is None else post_t[idx]
                u_post = float(m_vec.norm().item())
        else:
            u_pre = 0.0
            u_decayed = 0.0
            if mem is not None:
                s_i = sub_idx if (sub_idx is not None and 0 <= sub_idx < mem.size(0)) else -1
                m_vec = mem[s_i].mean(dim=0) if idx is None else mem[s_i, idx]
                u_post = float(m_vec.norm().item())

        return {
            "rate": rate,
            "sub_rates": sub_rates,
            "sub_counts": sub_counts,
            "active_ch": active_ch,
            "u_pre": u_pre,
            "u_decayed": u_decayed,
            "u_post": u_post,
        }

    def _draw_graph_tab(self, snap: DecisionSnapshot) -> None:
        cv = self.graph_canvas
        cv.delete("all")
        self._graph_nodes.clear()
        self._graph_edges.clear()

        w = max(460, cv.winfo_width() or 540)
        h = max(340, cv.winfo_height() or 520)

        n_r = len(snap.robot_ids)
        n_t = len(snap.task_uids)
        n_s = len(snap.station_ids) or 2
        station_ids = snap.station_ids or ["cp1_start", "cp2_in"]

        # Column X coordinates with generous horizontal breathing room
        col_x = {
            "enc": max(106.0, w * 0.19),
            "lif1": w * 0.41,
            "lif2": w * 0.62,
            "wta": min(w - 94.0, w * 0.81),
        }

        # Column Headers
        headers = [
            ("enc", "GRAPH ENC", T.TEXT_PRIMARY),
            ("lif1", "CT-LIF 1" if snap.is_spiking else "CONV1 SILU", T.ACCENT_CORAL if snap.is_spiking else T.ACCENT_CYAN),
            ("lif2", "CT-LIF 2" if snap.is_spiking else "CONV2 SILU", T.ACCENT_CORAL if snap.is_spiking else T.ACCENT_CYAN),
            ("wta", "POINTER / WTA", T.ACCENT_AMBER),
        ]
        for key, title, col in headers:
            cv.create_text(
                col_x[key], 18, text=title, fill=col, font=T.font_sans(9, "bold")
            )

        # Row Y layout for Cols 1-3: Robots, Tasks, Stations, Roadmap
        top_y = 54.0
        bot_y = h - 22.0
        total_rows = n_r + n_t + n_s + 1
        row_step = max(20.0, (bot_y - top_y) / max(1, total_rows + 1.8))
        radius = max(9.0, min(14.5, row_step * 0.35))

        entity_specs: List[Tuple[str, Optional[int], str, float]] = []
        y_cursor = top_y + radius
        for i, rid in enumerate(snap.robot_ids):
            entity_specs.append(("robot", i, f"R{rid}", y_cursor))
            y_cursor += row_step
        y_cursor += row_step * 0.35
        for j, item_name in enumerate(snap.task_items):
            short = item_name.capitalize()[:4]
            entity_specs.append(("task", j, f"T{j}:{short}", y_cursor))
            y_cursor += row_step
        y_cursor += row_step * 0.45
        for s_idx, sid in enumerate(station_ids):
            entity_specs.append(("station", s_idx, sid, y_cursor))
            y_cursor += row_step
        y_cursor += row_step * 0.30
        entity_specs.append(("roadmap", None, f"Aisles({snap.roadmap_count})", min(bot_y - radius, y_cursor)))

        # Register Col 1..3 nodes
        for ntype, idx, label, ny in entity_specs:
            id_suffix = f"{ntype}_{idx if idx is not None else 'all'}"
            # Col 1: Graph Enc
            enc_t = snap.enc_norms.get(ntype)
            if enc_t is not None:
                enc_norm = float(enc_t.mean().item()) if idx is None else float(enc_t[idx].item())
            else:
                enc_norm = 0.0
            self._graph_nodes[f"enc:{id_suffix}"] = {
                "id": f"enc:{id_suffix}",
                "col": "enc",
                "x": col_x["enc"],
                "y": ny,
                "r": radius,
                "ntype": ntype,
                "idx": idx,
                "label": label,
                "enc_norm": enc_norm,
                "persistent": ntype in ("robot", "station"),
            }
            # Col 2: CT-LIF 1
            dyn1 = self._get_node_dynamics(snap, 1, ntype, idx)
            self._graph_nodes[f"lif1:{id_suffix}"] = {
                "id": f"lif1:{id_suffix}",
                "col": "lif1",
                "x": col_x["lif1"],
                "y": ny,
                "r": radius,
                "ntype": ntype,
                "idx": idx,
                "label": label,
                "dyn": dyn1,
                "persistent": ntype in ("robot", "station"),
            }
            # Col 3: CT-LIF 2
            dyn2 = self._get_node_dynamics(snap, 2, ntype, idx)
            self._graph_nodes[f"lif2:{id_suffix}"] = {
                "id": f"lif2:{id_suffix}",
                "col": "lif2",
                "x": col_x["lif2"],
                "y": ny,
                "r": radius,
                "ntype": ntype,
                "idx": idx,
                "label": label,
                "dyn": dyn2,
                "persistent": ntype in ("robot", "station"),
            }

        # Register Col 4: Pointer / WTA Action Nodes (Tasks + NO_OP)
        wta_count = n_t + 1
        wta_step = max(20.0, (bot_y - top_y - 20.0) / max(1, wta_count))
        wta_r = max(9.0, min(14.0, wta_step * 0.34))
        chosen_tasks = set(snap.chosen.values())
        for j in range(n_t):
            wy = top_y + 12.0 + j * wta_step
            short = snap.task_items[j].capitalize()[:4]
            self._graph_nodes[f"wta:task_{j}"] = {
                "id": f"wta:task_{j}",
                "col": "wta",
                "x": col_x["wta"],
                "y": wy,
                "r": wta_r,
                "ntype": "action",
                "idx": j,
                "label": f"T{j}:{short}",
                "chosen": j in chosen_tasks,
                "persistent": False,
            }
        noop_y = top_y + 12.0 + n_t * wta_step
        self._graph_nodes["wta:noop"] = {
            "id": "wta:noop",
            "col": "wta",
            "x": col_x["wta"],
            "y": noop_y,
            "r": wta_r,
            "ntype": "action",
            "idx": n_t,
            "label": "NO_OP",
            "chosen": False,
            "persistent": False,
        }

        # Build Edge List
        # 1. Enc -> LIF1 residual feeds
        for ntype, idx, _, _ in entity_specs:
            suf = f"{ntype}_{idx if idx is not None else 'all'}"
            self._graph_edges.append({
                "src": f"enc:{suf}",
                "dst": f"lif1:{suf}",
                "kind": "msg",
                "active": True,
                "ticks": False,
            })

        # 2. LIF1 -> LIF2 relational message passing
        for ntype, idx, _, _ in entity_specs:
            suf = f"{ntype}_{idx if idx is not None else 'all'}"
            self._graph_edges.append({
                "src": f"lif1:{suf}",
                "dst": f"lif2:{suf}",
                "kind": "msg",
                "active": True,
                "ticks": False,
            })
        # Task -> Station edges
        for j, tinfo in enumerate(snap.task_meta_info):
            dest = tinfo.get("dest", "cp1_start")
            s_idx = station_ids.index(dest) if dest in station_ids else 0
            self._graph_edges.append({
                "src": f"lif1:task_{j}",
                "dst": f"lif2:station_{s_idx}",
                "kind": "msg",
                "active": bool(snap.avail_mask[j].item()),
                "ticks": False,
            })
        # Robot <-> Roadmap edge
        for i in range(n_r):
            self._graph_edges.append({
                "src": f"lif1:robot_{i}",
                "dst": "lif2:roadmap_all",
                "kind": "msg",
                "active": True,
                "ticks": False,
            })
        # Top active Robot <-> Task message passing edges with spike-train ticks
        for i in range(n_r):
            row_p = snap.assign_probs[i, :n_t]
            top_t = int(torch.argmax(row_p).item()) if n_t > 0 else 0
            if n_t > 0:
                self._graph_edges.append({
                    "src": f"lif1:robot_{i}",
                    "dst": f"lif2:task_{top_t}",
                    "kind": "msg",
                    "active": True,
                    "ticks": snap.is_spiking,
                })

        # 3. LIF2 Robot -> Pointer / WTA Task edges
        statuses = self._compute_decoder_statuses(snap)
        for i in range(n_r):
            is_idle = bool(snap.idle_mask[i].item())
            chosen_t = snap.chosen.get(i)
            # Show chosen, masked competitors with prob > 0.05, and top unselected candidate
            probs_row = snap.assign_probs[i, :n_t]
            top_k_t = set(torch.topk(probs_row, k=min(2, n_t)).indices.tolist()) if n_t > 0 else set()
            for j in range(n_t):
                st = statuses[(i, j)]
                p = float(snap.assign_probs[i, j].item())
                if st == "CHOSEN":
                    kind = "wta_chosen"
                elif st == "MASKED_TAKEN" and is_idle and (j in top_k_t or p > 0.05):
                    kind = "wta_masked"
                elif j in top_k_t and is_idle:
                    kind = "wta_candidate"
                else:
                    continue
                self._graph_edges.append({
                    "src": f"lif2:robot_{i}",
                    "dst": f"wta:task_{j}",
                    "kind": kind,
                    "r_idx": i,
                    "t_idx": j,
                    "status": st,
                    "prob": p,
                    "logit": float(snap.assign_logits[i, j].item()),
                    "edge_feat": snap.edge_attr[i, j].tolist(),
                })
            if is_idle and chosen_t is None:
                self._graph_edges.append({
                    "src": f"lif2:robot_{i}",
                    "dst": "wta:noop",
                    "kind": "wta_chosen",
                    "r_idx": i,
                    "t_idx": n_t,
                    "status": "CHOSEN",
                    "prob": float(snap.assign_probs[i, n_t].item()),
                    "logit": float(snap.assign_logits[i, n_t].item()),
                    "edge_feat": None,
                })

        # Determine active focus (pinned overrides hovered)
        focus_node = self._graph_pinned_node or self._graph_hovered_node
        focus_edge = self._graph_pinned_edge if self._graph_pinned_edge is not None else self._graph_hovered_edge

        # Draw Edges
        for e_idx, edge in enumerate(self._graph_edges):
            src_n = self._graph_nodes.get(edge["src"])
            dst_n = self._graph_nodes.get(edge["dst"])
            if not src_n or not dst_n:
                continue
            x0, y0 = src_n["x"] + src_n["r"], src_n["y"]
            x1, y1 = dst_n["x"] - dst_n["r"], dst_n["y"]
            edge["coords"] = (x0, y0, x1, y1)

            is_focused_edge = (focus_edge == e_idx) or (
                focus_node is not None and (edge["src"] == focus_node or edge["dst"] == focus_node)
            )
            dimmed = (focus_node is not None or focus_edge is not None) and not is_focused_edge

            kind = edge["kind"]
            if kind == "wta_chosen":
                col = T.ACCENT_CORAL if not dimmed else "#3B1822"
                width = 3.2 if is_focused_edge else 2.5
                dash: Any = ()
                arrow = tk.LAST
            elif kind == "wta_masked":
                col = T.ACCENT_AMBER if not dimmed else "#36260E"
                width = 2.0 if is_focused_edge else 1.4
                dash = (5, 4)
                arrow = tk.LAST
            elif kind == "wta_candidate":
                col = "#64748B" if not dimmed else "#1F2631"
                width = 1.8 if is_focused_edge else 1.0
                dash = ()
                arrow = tk.LAST
            else:
                if dimmed:
                    col = "#1A202B"
                elif edge.get("active", True):
                    col = "#3E4A5E" if not is_focused_edge else T.ACCENT_CYAN
                else:
                    col = "#252D3A"
                width = 1.8 if is_focused_edge else 1.1
                dash = () if edge.get("active", True) else (3, 3)
                arrow = tk.NONE

            # Smooth curved Bezier spline (horizontal tangents)
            dx = x1 - x0
            cx_a = x0 + dx * 0.42
            cx_b = x1 - dx * 0.42
            cv.create_line(
                x0, y0, cx_a, y0, cx_b, y1, x1, y1,
                fill=col,
                width=width,
                dash=dash,
                arrow=arrow,
                smooth=True,
                splinesteps=18,
            )

            # Mini vertical spike-train ticks on active message-passing edges
            if edge.get("ticks") and not dimmed:
                for frac in (0.36, 0.45, 0.54, 0.63):
                    # Approximate point along cubic Bezier
                    u = 1.0 - frac
                    tx = (u**3) * x0 + 3 * (u**2) * frac * cx_a + 3 * u * (frac**2) * cx_b + (frac**3) * x1
                    ty = (u**3) * y0 + 3 * (u**2) * frac * y0 + 3 * u * (frac**2) * y1 + (frac**3) * y1
                    cv.create_line(tx, ty - 4.5, tx, ty + 4.5, fill=T.ACCENT_AMBER, width=1.5)

        # Draw Nodes
        sub_idx = self._selected_substep_index()
        for nid, node in self._graph_nodes.items():
            cx, cy, r = node["x"], node["y"], node["r"]
            col_type = node["col"]
            is_focused = focus_node == nid
            if focus_edge is not None and 0 <= focus_edge < len(self._graph_edges):
                fe = self._graph_edges[focus_edge]
                if fe["src"] == nid or fe["dst"] == nid:
                    is_focused = True

            if col_type == "enc":
                norm_v = node.get("enc_norm", 0.0)
                glow_w = 1.4 + min(2.4, norm_v * 0.40)
                if is_focused:
                    cv.create_oval(
                        cx - r - 3.5, cy - r - 3.5, cx + r + 3.5, cy + r + 3.5,
                        outline=T.ACCENT_CYAN, width=2.0
                    )
                cv.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    fill=T.BG_INPUT, outline=T.TEXT_PRIMARY, width=glow_w
                )
                # Pulse / input current glyph inside
                cv.create_line(
                    cx - r * 0.52, cy + 2,
                    cx - r * 0.18, cy + 2,
                    cx, cy - r * 0.46,
                    cx + r * 0.18, cy + 2,
                    cx + r * 0.52, cy + 2,
                    fill=T.ACCENT_CYAN, width=1.4,
                )
            elif col_type in ("lif1", "lif2"):
                dyn = node["dyn"]
                rate = dyn["rate"]
                sub_rates = dyn["sub_rates"]
                outline_col = T.ACCENT_CORAL if snap.is_spiking else T.ACCENT_CYAN
                fill_col = _lerp_color(
                    (22, 27, 34),
                    (190, 42, 74) if snap.is_spiking else (14, 116, 144),
                    min(1.0, rate * 1.8),
                )

                # Persistent self-loop decay arc above robot/station nodes;
                # place decay text above top node of each persistent group so it never collides
                if node["persistent"] and snap.is_spiking:
                    arc_y0 = cy - r - 9
                    cv.create_arc(
                        cx - r * 0.65, arc_y0, cx + r * 0.65, cy - r + 4,
                        start=0, extent=180, style=tk.ARC, outline="#FB7185", width=1.4
                    )
                    if node["idx"] == 0:
                        cv.create_text(
                            cx, arc_y0 - 8,
                            text=f"e^(-dt/τ)={snap.decay_factor:.2f}",
                            fill="#FB7185",
                            font=T.font_mono(8, "bold"),
                        )

                if is_focused:
                    cv.create_oval(
                        cx - r - 3.5, cy - r - 3.5, cx + r + 3.5, cy + r + 3.5,
                        outline=T.ACCENT_CYAN, width=2.0
                    )
                cv.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    fill=fill_col, outline=outline_col, width=2.2 if is_focused else 1.7
                )

                # Mini 4-bar substep spike-train glyph inside circle
                bar_w = max(2.2, (r * 1.24) / 4.0)
                bx_start = cx - bar_w * 2.0
                for s_i in range(4):
                    sr = sub_rates[s_i] if s_i < len(sub_rates) else 0.0
                    bh = max(2.0, min(r * 1.05, sr * r * 2.1))
                    bx = bx_start + s_i * bar_w
                    bar_col = T.ACCENT_AMBER if (sub_idx == s_i or sr > 0.2) else T.TEXT_PRIMARY
                    cv.create_rectangle(
                        bx + 0.6, cy + r * 0.45 - bh, bx + bar_w - 0.6, cy + r * 0.45,
                        fill=bar_col, outline=""
                    )
            else:  # Pointer / WTA
                is_chosen = node.get("chosen", False)
                if is_focused:
                    cv.create_oval(
                        cx - r - 3.5, cy - r - 3.5, cx + r + 3.5, cy + r + 3.5,
                        outline=T.ACCENT_CYAN, width=2.0
                    )
                cv.create_oval(
                    cx - r, cy - r, cx + r, cy + r,
                    fill=T.ACCENT_CORAL_BG if is_chosen else T.BG_INPUT,
                    outline=T.ACCENT_CORAL if is_chosen else T.ACCENT_AMBER,
                    width=2.4 if is_chosen else 1.5,
                )

            # Node label (crisp >=9pt monospace, ample margin)
            if col_type == "enc":
                cv.create_text(
                    cx - r - 8, cy,
                    text=node["label"],
                    fill=T.TEXT_PRIMARY,
                    anchor=tk.E,
                    font=T.font_mono(9),
                )
            elif col_type == "wta":
                cv.create_text(
                    cx + r + 8, cy,
                    text=node["label"],
                    fill=T.ACCENT_CORAL if node.get("chosen") else T.ACCENT_AMBER,
                    anchor=tk.W,
                    font=T.font_mono(9, "bold"),
                )

        # Draw Floating Tooltip if focused
        if focus_node is not None and focus_node in self._graph_nodes:
            lines = self._format_node_tooltip(snap, self._graph_nodes[focus_node])
            self.graph_detail_lbl.config(text="  |  ".join(lines), fg=T.TEXT_PRIMARY)
            self._draw_graph_tooltip(cv, self._graph_hover_xy[0], self._graph_hover_xy[1], lines, w, h)
        elif focus_edge is not None and 0 <= focus_edge < len(self._graph_edges):
            lines = self._format_edge_tooltip(snap, self._graph_edges[focus_edge])
            self.graph_detail_lbl.config(text="  |  ".join(lines), fg=T.TEXT_PRIMARY)
            self._draw_graph_tooltip(cv, self._graph_hover_xy[0], self._graph_hover_xy[1], lines, w, h)

    def _format_node_tooltip(self, snap: DecisionSnapshot, node: Dict[str, Any]) -> List[str]:
        ntype = node["ntype"]
        idx = node["idx"]
        pers_str = "Persistent (e^-dt/tau)" if node["persistent"] else "Ephemeral (reset)"
        lines = [f"[{node['col'].upper()}] {node['label']} | type={ntype} | {pers_str}"]

        if node["col"] in ("lif1", "lif2"):
            dyn = node["dyn"]
            if snap.is_spiking:
                s_prof = "/".join(str(c) for c in dyn["sub_counts"])
                lines.append(
                    f"rate={dyn['rate']:.3f} | ch={dyn['active_ch']}/64 | s1..s4=[{s_prof}]"
                )
                if node["persistent"]:
                    lines.append(
                        f"U: pre={dyn['u_pre']:.2f} -> decayed={dyn['u_decayed']:.2f} -> post={dyn['u_post']:.2f}"
                    )
                else:
                    lines.append(f"U: pre=0.00 (reset) -> post={dyn['u_post']:.2f}")
            else:
                lines.append(f"Dense ANN SiLU | act={dyn['rate']:.3f} | ch={dyn['active_ch']}/64")
                lines.append("U: N/A (Dense ANN)")
        elif node["col"] == "enc":
            lines.append(f"enc_x L2 norm={node.get('enc_norm', 0.0):.3f}")

        # Physical state
        if ntype == "robot" and idx is not None and idx < len(snap.robot_states_info):
            ri = snap.robot_states_info[idx]
            st_str = "IDLE" if ri["is_idle"] else ("CHG" if ri["is_charging"] else "BUSY")
            lines.append(f"pos=({ri['x']:.1f},{ri['y']:.1f}) SoC={ri['soc']:.2f} [{st_str}]")
        elif ntype == "task" and idx is not None and idx < len(snap.task_meta_info):
            ti = snap.task_meta_info[idx]
            av_str = "AVAIL" if ti["avail"] else "TAKEN"
            lines.append(f"wave={ti['wave']} slack={ti['slack']:+.2f} dest={ti['dest']} [{av_str}]")
        elif ntype == "station" and idx is not None and idx < len(snap.station_queue_counts):
            lines.append(f"queued_tasks={snap.station_queue_counts[idx]}")
        elif ntype == "roadmap":
            lines.append(f"roadmap_nodes={snap.roadmap_count}")

        return lines

    def _format_edge_tooltip(self, snap: DecisionSnapshot, edge: Dict[str, Any]) -> List[str]:
        if "r_idx" in edge and "t_idx" in edge:
            r_i = edge["r_idx"]
            t_j = edge["t_idx"]
            rid = snap.robot_ids[r_i]
            t_lbl = "NO_OP" if t_j >= len(snap.task_items) else snap.task_items[t_j].capitalize()
            lines = [
                f"Edge (R{rid} -> {t_lbl}) | status={edge['status']}",
                f"logit={edge['logit']:+.3f} | prob={edge['prob']:.3f}",
            ]
            ef = edge.get("edge_feat")
            if ef is not None:
                lines.append(
                    f"d_rb={ef[0]:.3f} d_bi={ef[1]:.3f} dc={ef[2]:.2f} slack={ef[3]:+.2f} soc={ef[4]:.3f}"
                )
            return lines
        return [f"Message-Passing Edge: {edge['src']} -> {edge['dst']}"]

    @staticmethod
    def _draw_graph_tooltip(
        cv: tk.Canvas,
        mx: float,
        my: float,
        lines: List[str],
        cw: float,
        ch: float,
    ) -> None:
        if not lines:
            return
        max_len = max(len(l) for l in lines)
        box_w = min(cw - 16, max(190, max_len * 7.2 + 18))
        box_h = len(lines) * 16 + 12
        bx = min(max(8.0, mx + 14), max(8.0, cw - box_w - 8))
        by = min(max(8.0, my - box_h - 10), max(8.0, ch - box_h - 8))
        cv.create_rectangle(
            bx, by, bx + box_w, by + box_h, fill=T.BG_CARD, outline=T.ACCENT_CYAN, width=1.5
        )
        for idx, line in enumerate(lines):
            cv.create_text(
                bx + 9, by + 7 + idx * 16,
                text=line, fill=T.TEXT_PRIMARY, anchor=tk.NW, font=T.font_mono(9)
            )

    @staticmethod
    def _point_to_seg_dist(
        px: float, py: float, x0: float, y0: float, x1: float, y1: float
    ) -> float:
        dx, dy = x1 - x0, y1 - y0
        len_sq = dx * dx + dy * dy
        if len_sq < 1e-6:
            return math.hypot(px - x0, py - y0)
        t = max(0.0, min(1.0, ((px - x0) * dx + (py - y0) * dy) / len_sq))
        return math.hypot(px - (x0 + t * dx), py - (y0 + t * dy))

    def _hit_test_graph(self, x: float, y: float) -> Tuple[Optional[str], Optional[int]]:
        for nid, node in self._graph_nodes.items():
            if math.hypot(x - node["x"], y - node["y"]) <= node["r"] + 4.0:
                return nid, None
        best_e: Optional[int] = None
        best_d = 6.5
        for e_idx, edge in enumerate(self._graph_edges):
            if "coords" not in edge or "r_idx" not in edge:
                continue
            d = self._point_to_seg_dist(x, y, *edge["coords"])
            if d < best_d:
                best_d = d
                best_e = e_idx
        return None, best_e

    def _on_graph_hover(self, event: tk.Event) -> None:
        if self._current_snapshot is None:
            return
        self._graph_hover_xy = (float(event.x), float(event.y))
        if self._graph_pinned_node is not None or self._graph_pinned_edge is not None:
            return
        nid, e_idx = self._hit_test_graph(event.x, event.y)
        if nid != self._graph_hovered_node or e_idx != self._graph_hovered_edge:
            self._graph_hovered_node = nid
            self._graph_hovered_edge = e_idx
            self._draw_graph_tab(self._current_snapshot)

    def _on_graph_click(self, event: tk.Event) -> None:
        if self._current_snapshot is None:
            return
        self._graph_hover_xy = (float(event.x), float(event.y))
        nid, e_idx = self._hit_test_graph(event.x, event.y)
        if nid is not None:
            self._graph_pinned_node = None if self._graph_pinned_node == nid else nid
            self._graph_pinned_edge = None
        elif e_idx is not None:
            self._graph_pinned_edge = None if self._graph_pinned_edge == e_idx else e_idx
            self._graph_pinned_node = None
        else:
            self._graph_pinned_node = None
            self._graph_pinned_edge = None
        self._draw_graph_tab(self._current_snapshot)

    def _on_graph_leave(self, _event: tk.Event) -> None:
        if self._graph_hovered_node is not None or self._graph_hovered_edge is not None:
            self._graph_hovered_node = None
            self._graph_hovered_edge = None
            if self._current_snapshot is not None:
                self._draw_graph_tab(self._current_snapshot)

