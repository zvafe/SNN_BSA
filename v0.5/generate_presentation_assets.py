#!/usr/bin/env python3
"""Generate presentation-ready figures & side-by-side animation for v0.5 CT-SGNN.

Outputs into `v0.5/presentation_assets/`:
1. fig1_benchmark_30seeds.png  — 30-seed JTI Pipera results with 95% CIs (from paper Table 1).
2. fig2_brain_xray_seed9006.png — Live 4-panel SGNNProbe Brain X-Ray on unseen seed 9006.
3. fig3_greedy_vs_ctsgnn_seed9006.gif — Side-by-side animated GIF (Greedy vs CT-SGNN).
4. fig4_architecture_pipeline.png — Crisp system block diagram for slides.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from sim.colab_viz import (
    ACCENT_AMBER,
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    ACCENT_VIOLET,
    BG_DARK,
    BG_PANEL,
    BORDER,
    TEXT_MUTED,
    TEXT_PRIMARY,
    animate_comparison_html,
    plot_decision_xray,
    record_episode,
)
from sim.sgnn_orchestrator import SGNNOrchestratorNet, SGNNOrchestratorPolicy
from sim.teacher_ortools import GreedyDotOrchestrator
from sim.world_map import WorldMap


OUT_DIR = Path(__file__).resolve().parent / "presentation_assets"


def make_fig1_benchmark(out_path: Path) -> None:
    """4-panel bar chart of the 30-seed held-out results (paper/main.tex Table 1)."""
    policies = ["Greedy", "CT-SGNN\n(Ours)", "Dense-GNN\n(Ablation)", "Hungarian\nTeacher"]
    colors = [ACCENT_CORAL, ACCENT_CYAN, ACCENT_AMBER, ACCENT_EMERALD]

    panels = [
        (
            "Total Intake Starvation (s) ↓",
            [771.91, 693.77, 685.25, 632.69],
            [67.71, 60.88, 33.47, 28.06],
            "-10.1% vs Greedy\n(p = 3.5e-5)",
        ),
        (
            "Wave-2 (CP2) Starvation (s) ↓",
            [482.44, 399.72, 402.42, 361.10],
            [58.23, 55.94, 23.47, 21.51],
            "-17.1% vs Greedy",
        ),
        (
            "Robot Contact Events (steps) ↓",
            [221.8, 65.6, 28.2, 6.2],
            [0.0, 0.0, 0.0, 0.0],
            "-70.4% vs Greedy",
        ),
        (
            "Mean Batch Makespan (s) ↓",
            [253.05, 245.83, 244.17, 234.89],
            [11.09, 13.97, 9.57, 6.14],
            "-2.9% vs Greedy",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=180, facecolor=BG_DARK)
    fig.suptitle(
        "JTI Pipera 2-Wave Scheduling — 30 Held-Out Shifts (Mean ± 95% CI)",
        color=TEXT_PRIMARY,
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    x = np.arange(len(policies))
    for ax, (title, vals, cis, callout) in zip(axes.flat, panels):
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_MUTED, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(BORDER)

        yerr = cis if any(c > 0 for c in cis) else None
        bars = ax.bar(
            x,
            vals,
            width=0.58,
            color=colors,
            edgecolor="white",
            linewidth=0.6,
            yerr=yerr,
            capsize=4,
            error_kw={"ecolor": TEXT_PRIMARY, "elinewidth": 1.2},
            zorder=3,
        )
        ax.grid(axis="y", color=BORDER, linestyle="--", alpha=0.5, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(policies, color=TEXT_PRIMARY, fontsize=9, fontweight="bold")
        ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, fontweight="bold", pad=8)

        ymax = max(v + c for v, c in zip(vals, cis)) * 1.22
        ax.set_ylim(0, ymax)

        for bar, v, c in zip(bars, vals, cis):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + c + ymax * 0.025,
                f"{v:.1f}",
                color=TEXT_PRIMARY,
                fontsize=9,
                fontweight="bold",
                ha="center",
                va="bottom",
            )

        ax.text(
            0.97,
            0.92,
            callout,
            transform=ax.transAxes,
            color=ACCENT_CYAN,
            fontsize=9,
            fontweight="bold",
            ha="right",
            va="top",
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BG_DARK, edgecolor=ACCENT_CYAN, linewidth=1.0),
        )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)


def make_fig4_architecture(out_path: Path) -> None:
    """Clean horizontal architecture block diagram for slides."""
    fig, ax = plt.subplots(figsize=(14.0, 4.6), dpi=180, facecolor=BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4.6)
    ax.axis("off")

    ax.text(
        7.0,
        4.25,
        "CT-SGNN v0.5 — Event-Driven High-Level Orchestration Pipeline",
        color=TEXT_PRIMARY,
        fontsize=14,
        fontweight="bold",
        ha="center",
        va="center",
    )

    boxes = [
        (0.3, 1.35, 2.3, 2.2, ACCENT_EMERALD, "1. Factory State", "6 Robots, 8 Bays\n2 Intakes (CP1/CP2)\nDC Corridor (cap=2)\nEvent-driven Δt_k"),
        (3.1, 1.35, 2.4, 2.2, ACCENT_AMBER, "2. Hetero Graph", "4 Node Types\n8 Edge Relations\n5D Physical Edges:\ndist, DC, slack, SoC"),
        (6.0, 1.35, 2.7, 2.2, ACCENT_CYAN, "3. 2-Layer CT-SGNN", "GINE + SAGE Conv\nLIF (β=0.85, T_sub=4)\nPersistent U(t⁻)=e^(-Δt/τ)U\nTarget rate ≈ 15%"),
        (9.2, 1.35, 2.2, 2.2, ACCENT_VIOLET, "4. Pointer Decoder", "Autoregressive\nConflict-Free Masking\nIdentical in BC,\nPPO & Deployment"),
        (11.9, 1.35, 1.85, 2.2, ACCENT_CORAL, "5. Motion Ctrl", "Deterministic\nA* Roadmap\nSpur/DC Locks\nBattery FSM"),
    ]

    for (x, y, w, h, col, title, body) in boxes:
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
            facecolor=BG_PANEL, edgecolor=col, linewidth=2.0
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.32, title, color=col, fontsize=10.5, fontweight="bold", ha="center", va="center")
        ax.text(x + w / 2, y + h / 2 - 0.18, body, color=TEXT_PRIMARY, fontsize=8.8, ha="center", va="center", linespacing=1.45)

    # Arrows between boxes
    arrow_xs = [(2.68, 3.02), (5.58, 5.92), (8.78, 9.12), (11.48, 11.82)]
    for x0, x1 in arrow_xs:
        ax.annotate(
            "", xy=(x1, 2.45), xytext=(x0, 2.45),
            arrowprops=dict(arrowstyle="->", color=TEXT_PRIMARY, lw=2.0)
        )

    # Bottom feedback bar (Persistent membrane + training note)
    fb = patches.FancyBboxPatch(
        (0.3, 0.25), 13.45, 0.72, boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor=BG_PANEL, edgecolor=BORDER, linewidth=1.2
    )
    ax.add_patch(fb)
    ax.text(
        7.0,
        0.61,
        "Training: Stage 1 Truncated-BPTT Behavior Cloning (Hungarian Teacher, 200 shifts, Homeostasis λ=2.0)  →  "
        "Stage 2 Validation-Gated Semi-MDP PPO (Decoupled Dense Critic, KL stop 0.02)  →  ONNX Export (0.82 ms/decision)",
        color=TEXT_MUTED,
        fontsize=8.8,
        ha="center",
        va="center",
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=BG_DARK)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seed = 9006

    print("1/4 Generating fig1_benchmark_30seeds.png ...")
    make_fig1_benchmark(OUT_DIR / "fig1_benchmark_30seeds.png")

    print("2/4 Generating fig4_architecture_pipeline.png ...")
    make_fig4_architecture(OUT_DIR / "fig4_architecture_pipeline.png")

    print(f"3/4 Recording unseen seed {seed} (Greedy vs CT-SGNN + SGNNProbe) ...")
    wm = WorldMap()
    net = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4)
    net.load_state_dict(torch.load("weights/sgnn_jti_best.pt", map_location="cpu", weights_only=True))
    net.eval()
    sgnn_pol = SGNNOrchestratorPolicy(model=net, device=torch.device("cpu"), deterministic=True)
    greedy_pol = GreedyDotOrchestrator()

    tr_g = record_episode(wm, greedy_pol, policy_name="Greedy", seed=seed, sample_every_s=1.0)
    tr_s = record_episode(wm, sgnn_pol, policy_name="CT-SGNN", seed=seed, sample_every_s=1.0, use_probe=True)

    # Pick an informative epoch with multiple idle assignments
    best_snap = max(tr_s.snapshots, key=lambda s: len(s.chosen))
    fig = plot_decision_xray(best_snap, save_path=str(OUT_DIR / f"fig2_brain_xray_seed{seed}.png"))
    plt.close(fig)

    print(f"4/4 Rendering side-by-side GIF fig3_greedy_vs_ctsgnn_seed{seed}.gif ...")
    animate_comparison_html(
        tr_g,
        tr_s,
        wm,
        fps=10,
        stride=2,
        max_frames=90,
        save_path=str(OUT_DIR / f"fig3_greedy_vs_ctsgnn_seed{seed}.gif"),
    )

    print("\nAll presentation assets generated in:", OUT_DIR)
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
