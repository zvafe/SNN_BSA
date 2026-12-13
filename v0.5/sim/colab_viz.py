"""Headless visualization, animation, and Brain X-Ray tools for Google Colab (v0.5).

Pure PyTorch + Matplotlib module with zero Tkinter dependency. Designed to:
1. Record bit-exact event-driven JTI 2-wave shift rollouts (`record_episode`).
2. Render interactive HTML5 animations (`animate_shift_html`, `animate_comparison_html`)
   for single-policy or side-by-side (e.g., Greedy vs CT-SGNN) playback in Colab.
3. Render 4-panel CT-SGNN Brain X-Ray figures (`plot_decision_xray`) from any
   `DecisionSnapshot` captured by `SGNNProbe`.
4. Benchmark the exported ONNX graph (`benchmark_onnx`) on a single CPU thread.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import math
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from .dot_sim import DotWarehouseSim, SimMetrics
from .sgnn_inspector import DecisionSnapshot, EDGE_FEATURE_NAMES, SGNNProbe
from .world_map import WorldMap

# Dark engineering palette (high legibility in Colab & on projectors)
BG_DARK = "#0f172a"
BG_PANEL = "#1e293b"
BORDER = "#334155"
TEXT_PRIMARY = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#38bdf8"
ACCENT_EMERALD = "#34d399"
ACCENT_AMBER = "#fbbf24"
ACCENT_CORAL = "#fb7185"
ACCENT_VIOLET = "#a78bfa"

ROBOT_COLORS = [
    "#38bdf8",  # R0 cyan
    "#34d399",  # R1 emerald
    "#fbbf24",  # R2 amber
    "#fb7185",  # R3 coral
    "#a78bfa",  # R4 violet
    "#f97316",  # R5 orange
]


@dataclass
class FrameRecord:
    """Lightweight snapshot of the factory floor at a single timestamp."""

    sim_time: float
    robot_xy: Dict[int, Tuple[float, float]]
    robot_carrying: Dict[int, Optional[str]]
    robot_soc: Dict[int, float]
    robot_charging: Dict[int, bool]
    delivered: int
    total_items: int
    cp1_starv: float
    cp2_starv: float
    dc_occ: int
    collisions: int
    pending_wave1: int
    pending_wave2: int
    spike_rate: float = 0.0


@dataclass
class EpisodeTrace:
    """Recorded shift trajectory + optional SGNNProbe decision snapshots."""

    policy_name: str
    seed: int
    frames: List[FrameRecord]
    metrics: SimMetrics
    snapshots: List[DecisionSnapshot] = field(default_factory=list)
    mean_spike_rate: float = 0.0


def _capture_frame(sim: DotWarehouseSim, spike_rate: float = 0.0) -> FrameRecord:
    states = sim.interpreter.get_states()
    ctrl = sim.controller
    pending = sim.batch_queue.get_pending_items()
    p_w1 = sum(1 for it in pending if it.wave == 1)
    p_w2 = sum(1 for it in pending if it.wave == 2)
    m = sim.get_metrics()
    return FrameRecord(
        sim_time=float(sim.sim_time),
        robot_xy={rid: (float(st.x), float(st.y)) for rid, st in states.items()},
        robot_carrying={rid: st.carrying for rid, st in states.items()},
        robot_soc={rid: float(ctrl.get_soc(rid)) for rid in states},
        robot_charging={rid: bool(ctrl.is_charging(rid)) for rid in states},
        delivered=int(m.delivered),
        total_items=int(m.total_items),
        cp1_starv=float(m.cp1_starvation_s),
        cp2_starv=float(m.cp2_starvation_s),
        dc_occ=int(ctrl.dc_occupancy()),
        collisions=int(m.collisions),
        pending_wave1=p_w1,
        pending_wave2=p_w2,
        spike_rate=float(spike_rate),
    )


def record_episode(
    world_map: WorldMap,
    orchestrator: Any,
    policy_name: str = "Policy",
    seed: int = 9001,
    num_robots: int = 6,
    max_time: float = 450.0,
    num_batches: int = 5,
    jti_shift: bool = True,
    sample_every_s: float = 0.5,
    use_probe: bool = False,
) -> EpisodeTrace:
    """Run a bit-exact event-driven shift while sampling floor frames for animation."""
    sim = DotWarehouseSim(
        world_map=world_map,
        num_robots=num_robots,
        max_time=max_time,
        coarseness=0.0,
    )
    sim.reset(seed=seed, jti_shift=jti_shift, num_batches=num_batches)
    if hasattr(orchestrator, "reset"):
        orchestrator.reset()

    probe: Optional[SGNNProbe] = None
    if use_probe and hasattr(orchestrator, "model"):
        probe = SGNNProbe(model=orchestrator.model, maxlen=1000)

    frames: List[FrameRecord] = [_capture_frame(sim, 0.0)]
    rates: List[float] = []
    next_sample_t = sample_every_s
    last_rate = 0.0

    # Hook _update_waves_and_starvation so step_until_event remains bit-exact
    orig_update = sim._update_waves_and_starvation

    def _wrapped_update(dt: float) -> Dict[str, Any]:
        nonlocal next_sample_t
        res = orig_update(dt)
        if sim.sim_time + 1e-9 >= next_sample_t:
            frames.append(_capture_frame(sim, last_rate))
            while next_sample_t <= sim.sim_time + 1e-9:
                next_sample_t += sample_every_s
        return res

    sim._update_waves_and_starvation = _wrapped_update  # type: ignore[method-assign]

    try:
        dt_k = 0.1
        while sim.sim_time < sim.max_time and not sim.batch_queue.is_all_completed:
            if probe is not None:
                snap = probe.step_and_capture(orchestrator, sim, dt_k=dt_k)
                if snap is not None:
                    last_rate = float(snap.mean_rate)
                    rates.append(last_rate)
            else:
                orchestrator.step_orchestrate(sim, dt_k=dt_k)
                if hasattr(orchestrator, "last_mean_rate"):
                    last_rate = float(orchestrator.last_mean_rate)
                    rates.append(last_rate)

            elapsed, events, _ = sim.step_until_event(dt=0.1, max_wait_s=60.0)
            dt_k = elapsed
            if any(e.event_type == "EPISODE_DONE" for e in events):
                break
    finally:
        sim._update_waves_and_starvation = orig_update  # type: ignore[method-assign]
        if probe is not None:
            probe.remove_hooks()

    # Always append final frame
    if not frames or abs(frames[-1].sim_time - sim.sim_time) > 1e-3:
        frames.append(_capture_frame(sim, last_rate))

    return EpisodeTrace(
        policy_name=policy_name,
        seed=seed,
        frames=frames,
        metrics=sim.get_metrics(),
        snapshots=list(probe.history) if probe is not None else [],
        mean_spike_rate=float(np.mean(rates)) if rates else 0.0,
    )


def _draw_static_floor(ax: plt.Axes, world_map: WorldMap) -> None:
    """Draw walls, roadmap, storage bays, charging docks, and CP1/CP2 intakes."""
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(-0.2, world_map.width_m + 0.2)
    ax.set_ylim(-0.2, world_map.height_m + 0.2)
    ax.set_aspect("equal")
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER)

    # Roadmap edges
    for u, v in world_map.edges:
        if u in world_map.nodes and v in world_map.nodes:
            ux, uy = world_map.get_node_pos(u)
            vx, vy = world_map.get_node_pos(v)
            is_dc = u.startswith("dc_") or v.startswith("dc_")
            ax.plot(
                [ux, vx],
                [uy, vy],
                color=ACCENT_AMBER if is_dc else "#334155",
                linewidth=2.0 if is_dc else 1.0,
                alpha=0.55 if is_dc else 0.65,
                zorder=1,
            )

    # Obstacles
    for ob in world_map.obstacles:
        w, h = ob.size
        rect = patches.Rectangle(
            (ob.min_x, ob.min_y),
            w,
            h,
            facecolor="#1e293b",
            edgecolor="#475569",
            linewidth=0.8,
            zorder=2,
        )
        ax.add_patch(rect)

    # Highlight Delivery Corridor zone
    dc_pts = [
        world_map.get_node_pos(nid)
        for nid in world_map.nodes
        if nid.startswith("dc_")
    ]
    if dc_pts:
        xs = [p[0] for p in dc_pts]
        ys = [p[1] for p in dc_pts]
        dc_rect = patches.Rectangle(
            (min(xs) - 0.35, min(ys) - 0.25),
            (max(xs) - min(xs)) + 0.70,
            (max(ys) - min(ys)) + 0.50,
            facecolor=ACCENT_AMBER,
            edgecolor=ACCENT_AMBER,
            alpha=0.08,
            linestyle="--",
            linewidth=1.2,
            zorder=1,
        )
        ax.add_patch(dc_rect)
        ax.text(
            0.5 * (min(xs) + max(xs)),
            max(ys) + 0.32,
            "DC (cap=2)",
            color=ACCENT_AMBER,
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=4,
        )

    # Named nodes: bays, docks, intakes
    for nid, info in world_map.nodes.items():
        x, y = info["pos"]
        ntype = info.get("type", "waypoint")
        if ntype == "bay":
            ax.scatter([x], [y], s=48, marker="s", color="#38bdf8", alpha=0.85, zorder=3)
            short = nid.replace("bay_", "")
            ax.text(x, y - 0.22, short, color="#bae6fd", fontsize=6.5, ha="center", va="top", zorder=4)
        elif ntype == "dock":
            ax.scatter([x], [y], s=32, marker="^", color="#94a3b8", alpha=0.75, zorder=3)
        elif ntype == "intake":
            color = ACCENT_EMERALD if "cp1" in nid else ACCENT_CORAL
            ax.scatter([x], [y], s=110, marker="D", color=color, edgecolor="white", linewidth=0.8, zorder=4)
            label = "CP1 (Wave 1)" if "cp1" in nid else "CP2 (Wave 2)"
            ax.text(x, y + 0.24, label, color=color, fontsize=7.5, fontweight="bold", ha="center", va="bottom", zorder=5)


def _setup_robot_artists(
    ax: plt.Axes,
    n_robots: int,
    trail_len: int = 12,
    robot_radius: float = 0.16,
):
    """Create reusable Matplotlib artists for robots, trails, and carrying rings."""
    circles = []
    carry_rings = []
    labels = []
    trails = []
    for i in range(n_robots):
        c = ROBOT_COLORS[i % len(ROBOT_COLORS)]
        (trail_line,) = ax.plot([], [], color=c, linewidth=1.6, alpha=0.45, zorder=4)
        trails.append(trail_line)

        circle = patches.Circle(
            (0, 0), radius=robot_radius, facecolor=c, edgecolor="white", linewidth=1.0, zorder=6
        )
        ax.add_patch(circle)
        circles.append(circle)

        ring = patches.Circle(
            (0, 0),
            radius=robot_radius + 0.06,
            facecolor="none",
            edgecolor=ACCENT_AMBER,
            linewidth=2.0,
            visible=False,
            zorder=7,
        )
        ax.add_patch(ring)
        carry_rings.append(ring)

        txt = ax.text(0, 0, f"R{i}", color="#0f172a", fontsize=6.5, fontweight="bold", ha="center", va="center", zorder=8)
        labels.append(txt)

    return circles, carry_rings, labels, trails


def _update_robot_artists(
    frames: List[FrameRecord],
    idx: int,
    circles,
    carry_rings,
    labels,
    trails,
    trail_len: int = 12,
) -> None:
    fr = frames[min(idx, len(frames) - 1)]
    start_idx = max(0, min(idx, len(frames) - 1) - trail_len)
    end_idx = min(idx, len(frames) - 1)
    for rid in sorted(fr.robot_xy.keys()):
        if rid >= len(circles):
            continue
        x, y = fr.robot_xy[rid]
        circles[rid].center = (x, y)
        carry_rings[rid].center = (x, y)
        carry_rings[rid].set_visible(fr.robot_carrying.get(rid) is not None)
        labels[rid].set_position((x, y))

        tx = [frames[k].robot_xy[rid][0] for k in range(start_idx, end_idx + 1)]
        ty = [frames[k].robot_xy[rid][1] for k in range(start_idx, end_idx + 1)]
        trails[rid].set_data(tx, ty)


def _downsample_frames(frames: List[FrameRecord], stride: int, max_frames: int) -> List[FrameRecord]:
    out = frames[:: max(1, stride)]
    if len(out) > max_frames:
        idx = np.linspace(0, len(out) - 1, max_frames, dtype=int)
        out = [out[i] for i in idx]
    if out[-1] is not frames[-1]:
        out.append(frames[-1])
    return out


_NVENC_AVAILABLE: Optional[bool] = None


def _has_nvenc() -> bool:
    """Detect whether ffmpeg supports NVIDIA NVENC H.264 hardware encoding."""
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE
    if not shutil.which("ffmpeg"):
        _NVENC_AVAILABLE = False
        return False
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        _NVENC_AVAILABLE = "h264_nvenc" in out
    except Exception:
        _NVENC_AVAILABLE = False
    return _NVENC_AVAILABLE


def _anim_to_html(anim: animation.FuncAnimation, fps: int, render_mode: str = "auto") -> str:
    """Encode animation to HTML5 H.264 MP4 via FFMpegWriter, with safe jshtml fallback."""
    mode = (render_mode or "auto").lower()
    if mode in ("auto", "video") and shutil.which("ffmpeg"):
        try:
            writer = animation.FFMpegWriter(
                fps=fps,
                codec="libx264",
                extra_args=[
                    "-preset", "ultrafast",
                    "-crf", "26",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                ],
            )
            with tempfile.TemporaryDirectory() as tmpdir:
                mp4_path = os.path.join(tmpdir, "anim.mp4")
                anim.save(mp4_path, writer=writer)
                with open(mp4_path, "rb") as f:
                    b64 = base64.b64encode(f.read()).decode("ascii")
            return (
                '<video controls autoplay loop muted playsinline '
                'style="max-width:100%; height:auto; border-radius:6px; background:#0f172a;">'
                f'<source src="data:video/mp4;base64,{b64}" type="video/mp4">'
                'Your browser does not support HTML5 video.'
                '</video>'
            )
        except Exception as exc:
            print(f"[colab_viz] Video encoding failed ({exc}); falling back to jshtml.")
    return anim.to_jshtml(fps=fps)


def animate_shift_html(
    trace: EpisodeTrace,
    world_map: WorldMap,
    title: Optional[str] = None,
    fps: int = 12,
    stride: int = 1,
    max_frames: int = 120,
    save_path: Optional[str] = None,
    render_mode: str = "auto",
) -> str:
    """Create an interactive HTML5 animation of a single shift (ffmpeg MP4 video or jshtml)."""
    frames = _downsample_frames(trace.frames, stride=stride, max_frames=max_frames)

    # dpi=80 ensures even pixel dimensions (688x376) for yuv420p H.264 encoders
    fig, ax = plt.subplots(figsize=(8.6, 4.7), dpi=80, facecolor=BG_DARK)
    try:
        _draw_static_floor(ax, world_map)
        n_robots = len(frames[0].robot_xy)
        circles, carry_rings, labels, trails = _setup_robot_artists(ax, n_robots)

        title_str = title or f"{trace.policy_name}  |  Seed {trace.seed}"
        ax.set_title(title_str, color=TEXT_PRIMARY, fontsize=12, fontweight="bold", pad=10)
        hud = ax.text(
            0.01,
            -0.13,
            "",
            transform=ax.transAxes,
            color=TEXT_PRIMARY,
            fontsize=9,
            fontfamily="monospace",
            va="top",
        )
        plt.tight_layout()

        def _update(i: int):
            _update_robot_artists(frames, i, circles, carry_rings, labels, trails)
            fr = frames[i]
            tot_starv = fr.cp1_starv + fr.cp2_starv
            rate_part = f"  |  SpikeRate: {fr.spike_rate:.3f}" if trace.mean_spike_rate > 0 else ""
            hud.set_text(
                f"t={fr.sim_time:5.1f}s  |  Deliv: {fr.delivered}/{fr.total_items}  |  "
                f"Starv: {tot_starv:5.1f}s (CP2: {fr.cp2_starv:5.1f}s)  |  "
                f"DC: {fr.dc_occ}/2  |  Contacts: {fr.collisions}{rate_part}"
            )
            return [*circles, *carry_rings, *labels, *trails, hud]

        anim = animation.FuncAnimation(fig, _update, frames=len(frames), interval=1000 / fps, blit=False)
        if save_path:
            anim.save(save_path, fps=fps, dpi=120)
        return _anim_to_html(anim, fps=fps, render_mode=render_mode)
    finally:
        plt.close(fig)


def animate_comparison_html(
    trace_left: EpisodeTrace,
    trace_right: EpisodeTrace,
    world_map: WorldMap,
    fps: int = 12,
    stride: int = 1,
    max_frames: int = 120,
    save_path: Optional[str] = None,
    render_mode: str = "auto",
) -> str:
    """Create a synchronized side-by-side HTML5 animation comparing two policies."""
    f_l = _downsample_frames(trace_left.frames, stride=stride, max_frames=max_frames)
    f_r = _downsample_frames(trace_right.frames, stride=stride, max_frames=max_frames)
    n_frames = max(len(f_l), len(f_r))

    # dpi=80 ensures even pixel dimensions (1088x360) for yuv420p H.264 encoders
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 4.5), dpi=80, facecolor=BG_DARK)
    try:
        _draw_static_floor(ax_l, world_map)
        _draw_static_floor(ax_r, world_map)

        n_rob = len(f_l[0].robot_xy)
        art_l = _setup_robot_artists(ax_l, n_rob)
        art_r = _setup_robot_artists(ax_r, n_rob)

        ax_l.set_title(
            f"{trace_left.policy_name}  (Seed {trace_left.seed})",
            color=ACCENT_CORAL,
            fontsize=12,
            fontweight="bold",
            pad=8,
        )
        ax_r.set_title(
            f"{trace_right.policy_name}  (Seed {trace_right.seed})",
            color=ACCENT_CYAN,
            fontsize=12,
            fontweight="bold",
            pad=8,
        )

        hud_l = ax_l.text(0.01, -0.14, "", transform=ax_l.transAxes, color=TEXT_PRIMARY, fontsize=8.5, fontfamily="monospace", va="top")
        hud_r = ax_r.text(0.01, -0.14, "", transform=ax_r.transAxes, color=TEXT_PRIMARY, fontsize=8.5, fontfamily="monospace", va="top")
        plt.tight_layout()

        def _update(i: int):
            _update_robot_artists(f_l, i, *art_l)
            _update_robot_artists(f_r, i, *art_r)
            fl = f_l[min(i, len(f_l) - 1)]
            fr = f_r[min(i, len(f_r) - 1)]
            hud_l.set_text(
                f"t={fl.sim_time:5.1f}s | Deliv {fl.delivered}/{fl.total_items} | "
                f"Starv {fl.cp1_starv + fl.cp2_starv:5.1f}s (CP2 {fl.cp2_starv:5.1f}s) | Col {fl.collisions}"
            )
            hud_r.set_text(
                f"t={fr.sim_time:5.1f}s | Deliv {fr.delivered}/{fr.total_items} | "
                f"Starv {fr.cp1_starv + fr.cp2_starv:5.1f}s (CP2 {fr.cp2_starv:5.1f}s) | Col {fr.collisions}"
            )
            return [hud_l, hud_r]

        anim = animation.FuncAnimation(fig, _update, frames=n_frames, interval=1000 / fps, blit=False)
        if save_path:
            anim.save(save_path, fps=fps, dpi=120)
        return _anim_to_html(anim, fps=fps, render_mode=render_mode)
    finally:
        plt.close(fig)


def plot_decision_xray(
    snap: DecisionSnapshot,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Render a 4-panel Brain X-Ray figure for a single CT-SGNN DecisionSnapshot."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0), facecolor=BG_DARK)
    fig.suptitle(
        f"CT-SGNN Brain X-Ray — Epoch #{snap.epoch_idx}  |  t = {snap.sim_time:.1f}s  |  "
        f"Δt = {snap.dt_k:.2f}s (decay = {snap.decay_factor:.3f})  |  "
        f"Mean Spike Rate = {snap.mean_rate:.3f} (target {snap.target_spike_rate:.2f})",
        color=TEXT_PRIMARY,
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    for ax in axes.flat:
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_MUTED, labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color(BORDER)

    # --- Panel 1: Spike Raster (lif2_robot across 4 substeps) ---
    ax1 = axes[0, 0]
    spk = snap.spikes.get("lif2_robot")
    if spk is not None and spk.ndim == 3:
        # [T_sub, N_r, H] -> flatten substeps horizontally per robot
        t_sub, n_r, h_dim = spk.shape
        mat = spk.permute(1, 0, 2).reshape(n_r, t_sub * h_dim).numpy()
        ax1.imshow(mat, aspect="auto", cmap="magma", interpolation="nearest", vmin=0.0, vmax=1.0)
        for s in range(1, t_sub):
            ax1.axvline(s * h_dim - 0.5, color=ACCENT_CYAN, linestyle="--", linewidth=0.9, alpha=0.7)
        ax1.set_yticks(range(n_r))
        ax1.set_yticklabels([f"R{rid}" for rid in snap.robot_ids], color=TEXT_PRIMARY)
        ax1.set_xticks([(s + 0.5) * h_dim for s in range(t_sub)])
        ax1.set_xticklabels([f"Sub {s + 1}" for s in range(t_sub)], color=TEXT_PRIMARY)
        ax1.set_title("1. Layer-2 Robot Spike Raster (4 Substeps × 64 LIF Neurons)", color=ACCENT_CYAN, fontsize=10, fontweight="bold")
    else:
        ax1.text(0.5, 0.5, "Non-spiking policy (Dense-GNN)", color=TEXT_MUTED, ha="center", va="center")
        ax1.set_title("1. Spike Raster (N/A for Dense-GNN)", color=ACCENT_CYAN, fontsize=10, fontweight="bold")

    # --- Panel 2: Persistent Continuous-Time Membrane Norms ---
    ax2 = axes[0, 1]
    pre_r = snap.pre_mem.get("mem2_robot")
    post_r = snap.post_mem.get("mem2_robot")
    if post_r is not None:
        n_r = post_r.shape[0]
        x = np.arange(n_r)
        pre_norm = (pre_r.norm(dim=-1).numpy() * snap.decay_factor) if pre_r is not None else np.zeros(n_r)
        post_norm = post_r.norm(dim=-1).numpy()
        w = 0.36
        ax2.bar(x - w / 2, pre_norm, width=w, color=ACCENT_AMBER, alpha=0.85, label=f"Decayed Pre U(t⁻) [×{snap.decay_factor:.2f}]")
        ax2.bar(x + w / 2, post_norm, width=w, color=ACCENT_CYAN, alpha=0.9, label="Post-Decision U(t⁺)")
        ax2.set_xticks(x)
        ax2.set_xticklabels([f"R{rid}" for rid in snap.robot_ids], color=TEXT_PRIMARY)
        ax2.set_ylabel("L2 Membrane Norm ||U||₂", color=TEXT_MUTED)
        ax2.legend(facecolor=BG_DARK, edgecolor=BORDER, labelcolor=TEXT_PRIMARY, fontsize=8)
        ax2.set_title("2. Persistent CT-LIF Membrane State (Robots)", color=ACCENT_AMBER, fontsize=10, fontweight="bold")
    else:
        ax2.text(0.5, 0.5, "No persistent membrane state", color=TEXT_MUTED, ha="center", va="center")
        ax2.set_title("2. Persistent Membrane State", color=ACCENT_AMBER, fontsize=10, fontweight="bold")

    # --- Panel 3: Assignment Probability Matrix + Sequential Decode ---
    ax3 = axes[1, 0]
    probs = snap.assign_probs.numpy()
    n_r, n_cols = probs.shape
    im = ax3.imshow(probs, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    col_labels = [
        f"T{j}:{snap.task_items[j][:4]}" if j < len(snap.task_items) else "NO_OP"
        for j in range(n_cols)
    ]
    ax3.set_xticks(range(n_cols))
    ax3.set_xticklabels(col_labels, rotation=35, ha="right", color=TEXT_PRIMARY, fontsize=8)
    ax3.set_yticks(range(n_r))
    row_labels = [
        f"R{rid}{'*' if bool(snap.idle_mask[i].item()) else ''}"
        for i, rid in enumerate(snap.robot_ids)
    ]
    ax3.set_yticklabels(row_labels, color=TEXT_PRIMARY)

    # Annotate chosen assignments with decode rank
    rank_map = {r_idx: rank + 1 for rank, r_idx in enumerate(snap.decode_order)}
    for r_idx, t_idx in snap.chosen.items():
        rect = patches.Rectangle(
            (t_idx - 0.5, r_idx - 0.5), 1.0, 1.0, fill=False, edgecolor=ACCENT_EMERALD, linewidth=2.2
        )
        ax3.add_patch(rect)
        ax3.text(
            t_idx,
            r_idx,
            f"#{rank_map.get(r_idx, '')}\n{probs[r_idx, t_idx]:.2f}",
            color="white",
            fontsize=7.5,
            fontweight="bold",
            ha="center",
            va="center",
        )
    cbar = fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    ax3.set_title("3. Pointer Probabilities (* = idle, green box = chosen)", color=ACCENT_EMERALD, fontsize=10, fontweight="bold")

    # --- Panel 4: Physical 5D Edge Features for Chosen Pairs ---
    ax4 = axes[1, 1]
    if snap.chosen and snap.edge_attr.ndim == 3:
        feat_names = list(EDGE_FEATURE_NAMES)
        x = np.arange(len(feat_names))
        n_ch = len(snap.chosen)
        w = 0.75 / max(1, n_ch)
        for k, (r_idx, t_idx) in enumerate(snap.chosen.items()):
            vals = snap.edge_attr[r_idx, t_idx].numpy()
            offset = (k - (n_ch - 1) / 2.0) * w
            lbl = f"R{snap.robot_ids[r_idx]} → T{t_idx} ({snap.task_items[t_idx][:4]})"
            ax4.bar(x + offset, vals, width=w, color=ROBOT_COLORS[r_idx % len(ROBOT_COLORS)], alpha=0.9, label=lbl)
        ax4.set_xticks(x)
        ax4.set_xticklabels(feat_names, rotation=20, ha="right", color=TEXT_PRIMARY, fontsize=8)
        ax4.axhline(0.0, color=BORDER, linewidth=0.8)
        ax4.legend(facecolor=BG_DARK, edgecolor=BORDER, labelcolor=TEXT_PRIMARY, fontsize=8)
        ax4.set_title("4. 5D Physical Edge Features of Chosen Assignments", color=ACCENT_VIOLET, fontsize=10, fontweight="bold")
    else:
        ax4.text(0.5, 0.5, "No idle robots assigned at this epoch", color=TEXT_MUTED, ha="center", va="center")
        ax4.set_title("4. 5D Physical Edge Features", color=ACCENT_VIOLET, fontsize=10, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path:
        fig.savefig(save_path, dpi=150, facecolor=BG_DARK)
    return fig


def benchmark_onnx(
    onnx_path: str,
    n_warmup: int = 20,
    n_runs: int = 200,
    use_gpu: bool = False,
) -> Dict[str, Any]:
    """Benchmark latency of the exported CT-SGNN ONNX graph on CPU (1 thread) or CUDA GPU."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if use_gpu and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
    active_provider = sess.get_providers()[0]

    feed = {}
    for inp in sess.get_inputs():
        shape = [d if isinstance(d, int) else 1 for d in inp.shape]
        if len(shape) == 0:
            feed[inp.name] = np.array(0.5, dtype=np.float32)
        else:
            feed[inp.name] = np.random.randn(*shape).astype(np.float32) * 0.2

    for _ in range(n_warmup):
        sess.run(None, feed)

    times_ms = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        out = sess.run(None, feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "provider": active_provider,
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "sample_spike_rate": float(out[1]) if len(out) > 1 else 0.0,
    }


def warmup_model(
    model: Any,
    world_map: WorldMap,
    device: Any,
    n_iters: int = 5,
) -> float:
    """Run a few dummy forward passes to pre-compile CUDA kernels and allocate caches."""
    import torch
    from .sgnn_orchestrator import build_hetero_graph

    sim = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=60.0)
    sim.reset(seed=9001, jti_shift=True, num_batches=5)
    data, _ = build_hetero_graph(sim, dt_k=0.5, device=device)

    model.eval()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for _ in range(max(1, n_iters)):
            if hasattr(model, "reset_membrane"):
                model.reset_membrane()
            model(data, dt_k=0.5)
        if hasattr(model, "reset_membrane"):
            model.reset_membrane()
    if getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0


def benchmark_pytorch_inference(
    model: Any,
    world_map: WorldMap,
    device: Any,
    n_warmup: int = 20,
    n_runs: int = 200,
) -> Dict[str, float]:
    """Measure single-graph PyTorch forward latency on CPU or CUDA (with proper sync)."""
    import torch
    from .sgnn_orchestrator import build_hetero_graph

    sim = DotWarehouseSim(world_map=world_map, num_robots=6, max_time=60.0)
    sim.reset(seed=9001, jti_shift=True, num_batches=5)
    data, _ = build_hetero_graph(sim, dt_k=0.5, device=device)

    is_cuda = getattr(device, "type", str(device)) == "cuda" and torch.cuda.is_available()
    model.eval()

    with torch.inference_mode():
        for _ in range(n_warmup):
            if hasattr(model, "reset_membrane"):
                model.reset_membrane()
            model(data, dt_k=0.5)
        if is_cuda:
            torch.cuda.synchronize()

        times_ms = []
        for _ in range(n_runs):
            if hasattr(model, "reset_membrane"):
                model.reset_membrane()
            if is_cuda:
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                model(data, dt_k=0.5)
                end_ev.record()
                torch.cuda.synchronize()
                times_ms.append(float(start_ev.elapsed_time(end_ev)))
            else:
                t0 = time.perf_counter()
                model(data, dt_k=0.5)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

        if hasattr(model, "reset_membrane"):
            model.reset_membrane()

    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
    }
