#!/usr/bin/env python3
"""Statistical analysis, LaTeX table generator, and 300 DPI IEEE figure builder
for SCSS UPB AC paper results produced by `run_paper_experiments.py`.

Outputs into `<results_dir>/`:
  - `stats_summary.json`      (all aggregates, Wilcoxon p-values, Holm-Bonferroni, effect sizes)
  - `tables/table_main.tex`   (Main 50-seed multi-seed benchmark table, IEEE booktabs)
  - `tables/table_ablations.tex` (Controlled ablations: Persistence, Homeostasis, T_sub, BC vs PPO)
  - `tables/table_generalization.tex` (Fleet size N=4,6,8 + tight deadlines + 8-batch stress)
  - `tables/table_energy_deploy.tex` (Module-level AC vs MAC breakdown + ONNX/PyTorch latency)
  - `figures/fig1_layout_trajectories.{pdf,png}`
  - `figures/fig2_main_benchmark.{pdf,png}`
  - `figures/fig3_training_curves.{pdf,png}`
  - `figures/fig4_snn_dynamics_energy.{pdf,png}`
  - `figures/fig5_ablations.{pdf,png}`
  - `figures/fig6_generalization.{pdf,png}`
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

V05_DIR = Path(__file__).resolve().parent
if str(V05_DIR) not in sys.path:
    sys.path.insert(0, str(V05_DIR))

from sim.world_map import WorldMap


def _load_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parsed: Dict[str, Any] = {}
            for k, v in r.items():
                try:
                    parsed[k] = float(v)
                except (ValueError, TypeError):
                    parsed[k] = v
            rows.append(parsed)
    return rows


def _mean_ci95(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.array([v for v in vals if not math.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(arr.mean())
    ci = 1.96 * float(arr.std(ddof=1)) / math.sqrt(arr.size) if arr.size > 1 else 0.0
    return mean, ci


def _paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test + matched-pairs rank-biserial r."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    nz = diff[np.abs(diff) > 1e-12]
    if nz.size < 2:
        return {"p_value": 1.0, "stat": 0.0, "rank_biserial_r": 0.0, "mean_diff": float(diff.mean()) if diff.size else 0.0}
    res = stats.wilcoxon(xa, xb, alternative="two-sided", zero_method="wilcox")
    ranks = stats.rankdata(np.abs(nz))
    w_plus = float(ranks[nz > 0].sum())
    w_minus = float(ranks[nz < 0].sum())
    r_rb = (w_plus - w_minus) / max(w_plus + w_minus, 1e-12)
    return {
        "p_value": float(res.pvalue),
        "stat": float(res.statistic),
        "rank_biserial_r": float(r_rb),
        "mean_diff": float(diff.mean()),
    }


def _holm_bonferroni(p_dict: Dict[str, Dict[str, float]]) -> None:
    """Add `p_holm` in-place to each test dict using Holm-Bonferroni step-down."""
    items = sorted(p_dict.items(), key=lambda kv: kv[1]["p_value"])
    m = len(items)
    running_max = 0.0
    for idx, (_k, d) in enumerate(items):
        adj = min(1.0, d["p_value"] * (m - idx))
        running_max = max(running_max, adj)
        d["p_holm"] = running_max


def _per_test_seed_average(rows: List[Dict[str, Any]], metric: str) -> Dict[int, float]:
    """Average metric across training seeds for each test seed (for clean paired tests)."""
    by_seed: Dict[int, List[float]] = defaultdict(list)
    for r in rows:
        v = float(r[metric])
        if not math.isnan(v):
            by_seed[int(r["seed"])].append(v)
    return {s: float(np.mean(vs)) for s, vs in by_seed.items()}


def _seed_level_stats(rows: List[Dict[str, Any]], metric: str) -> Dict[str, float]:
    """Return both pooled test-seed (mean, ci95) and across-training-seed (mean, std)."""
    by_tseed: Dict[int, List[float]] = defaultdict(list)
    for r in rows:
        v = float(r[metric])
        if not math.isnan(v):
            by_tseed[int(r["train_seed"])].append(v)
    tseed_means = [float(np.mean(vs)) for vs in by_tseed.values() if vs]
    by_test_avg = _per_test_seed_average(rows, metric)
    mean, ci95 = _mean_ci95(list(by_test_avg.values()))
    t_std = float(np.std(tseed_means, ddof=1)) if len(tseed_means) > 1 else 0.0
    return {"mean": mean, "ci95": ci95, "train_seed_std": t_std, "n_train_seeds": len(tseed_means)}


def _fmt_pm(mean: float, pm: float, dec: int = 2) -> str:
    if math.isnan(mean):
        return "--"
    return f"{mean:.{dec}f}$\\pm${pm:.{dec}f}"


def _setup_ieee_style(dark: bool = False) -> Dict[str, str]:
    if dark:
        plt.rcParams.update({
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f8fafc",
            "grid.color": "#334155",
            "font.family": "DejaVu Sans",
            "font.size": 9,
        })
        return {"bg": "#0f172a", "panel": "#1e293b", "text": "#f8fafc", "muted": "#94a3b8", "border": "#475569"}
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#0f172a",
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "text.color": "#0f172a",
        "grid.color": "#e2e8f0",
        "font.family": "DejaVu Sans",
        "font.size": 9,
    })
    return {"bg": "white", "panel": "white", "text": "#0f172a", "muted": "#475569", "border": "#cbd5e1"}


def _save_fig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze SCSS UPB AC experiment results and build LaTeX + figures")
    parser.add_argument("--results-dir", type=str, required=True, help="Path to v0.5/results/<run_id>")
    parser.add_argument("--dark", action="store_true", help="Render dark-theme figures for presentation slides")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    tables_dir = res_dir / "tables"
    figs_dir = res_dir / ("figures_slides" if args.dark else "figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = _load_csv(res_dir / "raw_episodes.csv")
    train_rows = _load_csv(res_dir / "training_logs.csv")
    telem_rows = _load_csv(res_dir / "snn_telemetry.csv")
    ops_json = json.loads((res_dir / "ops_energy_breakdown.json").read_text()) if (res_dir / "ops_energy_breakdown.json").exists() else {}
    lat_json = json.loads((res_dir / "latency_benchmark.json").read_text()) if (res_dir / "latency_benchmark.json").exists() else {}
    traj_json = json.loads((res_dir / "trajectory_samples.json").read_text()) if (res_dir / "trajectory_samples.json").exists() else {}

    pal = _setup_ieee_style(dark=args.dark)

    # Group nominal rows by (policy, stage)
    nom_groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        if r.get("scenario") == "nominal":
            nom_groups[(str(r["policy"]), str(r["stage"]))].append(r)

    # 1. Compute Stats Summary & Paired Wilcoxon + Holm-Bonferroni
    metrics_list = [
        "delivery_rate", "all_delivered", "total_starv_s", "cp1_starv_s", "cp2_starv_s",
        "late_wave2_frac", "avg_batch_makespan_s", "shift_makespan_s", "throughput_bpm",
        "total_fleet_dist_m", "deadhead_ratio", "dc_wait_s", "mid_corridor_traversals",
        "contact_events", "contact_steps", "wall_blocked_steps", "teacher_top1_agreement", "mean_spike_rate",
    ]
    summary: Dict[str, Any] = {"nominal": {}, "wilcoxon": {}, "generalization": {}}
    for (pol, stg), rows in sorted(nom_groups.items()):
        key = f"{pol} ({stg})" if stg != "baseline" else pol
        summary["nominal"][key] = {m: _seed_level_stats(rows, m) for m in metrics_list}

    # Key paired statistical comparisons on nominal test seeds
    pairs = [
        ("CT-SGNN_vs_Greedy", ("CT-SGNN", "BC+PPO"), ("Greedy", "baseline")),
        ("CT-SGNN_vs_Dense-GNN", ("CT-SGNN", "BC+PPO"), ("Dense-GNN", "BC+PPO")),
        ("CT-SGNN_vs_Teacher", ("CT-SGNN", "BC+PPO"), ("Teacher", "baseline")),
        ("CT-SGNN_PPO_vs_BC", ("CT-SGNN", "BC+PPO"), ("CT-SGNN", "BC")),
    ]
    for metric in ("total_starv_s", "cp2_starv_s", "shift_makespan_s", "contact_events"):
        w_map: Dict[str, Dict[str, float]] = {}
        for pname, k1, k2 in pairs:
            if k1 in nom_groups and k2 in nom_groups:
                m1 = _per_test_seed_average(nom_groups[k1], metric)
                m2 = _per_test_seed_average(nom_groups[k2], metric)
                common = sorted(set(m1.keys()) & set(m2.keys()))
                if common:
                    w_map[pname] = _paired_wilcoxon([m1[s] for s in common], [m2[s] for s in common])
        _holm_bonferroni(w_map)
        summary["wilcoxon"][metric] = w_map

    # Generalization stats
    for scen in ("nominal", "fleet_4", "fleet_8", "tight_deadlines", "extended_8batches"):
        summary["generalization"][scen] = {}
        for pol, stg in [("Greedy", "baseline"), ("Teacher", "baseline"), ("Dense-GNN", "BC+PPO"), ("CT-SGNN", "BC+PPO")]:
            srows = [r for r in raw_rows if r.get("scenario") == scen and r.get("policy") == pol and r.get("stage") == stg]
            if srows:
                summary["generalization"][scen][pol] = {
                    m: _seed_level_stats(srows, m)
                    for m in ("delivery_rate", "total_starv_s", "cp2_starv_s", "contact_events", "wall_blocked_steps", "mid_corridor_traversals")
                }

    with open(res_dir / "stats_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 2. Generate LaTeX Tables
    # Table 1: Main Benchmark
    main_order = [
        ("Greedy", "baseline", "Greedy"),
        ("Teacher", "baseline", "Teacher (Hungarian)"),
        ("Dense-GNN", "BC", "Dense-GNN (BC)"),
        ("Dense-GNN", "BC+PPO", "Dense-GNN (BC+PPO)"),
        ("CT-SGNN", "BC", "CT-SGNN (BC)"),
        ("CT-SGNN", "BC+PPO", "CT-SGNN (BC+PPO)"),
    ]
    t1_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Held-out scheduling performance on the widened 12.6\\,m$\\times$5.0\\,m JTI layout (mean $\\pm$ 95\\% CI over test shifts; learned policies averaged across 5 training seeds). Lower is better except delivery.}",
        "\\label{tab:main}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "Policy & Deliv. (\\%) & Total Starv. (s) & CP2 Starv. (s) & Batch MS (s) & Contacts (ev.) & Blocked & Mid-Corr. \\\\",
        "\\midrule",
    ]
    for pol, stg, label in main_order:
        if (pol, stg) not in nom_groups:
            continue
        k = f"{pol} ({stg})" if stg != "baseline" else pol
        d = summary["nominal"][k]
        t1_lines.append(
            f"{label} & {d['delivery_rate']['mean']*100:.1f} & "
            f"{_fmt_pm(d['total_starv_s']['mean'], d['total_starv_s']['ci95'])} & "
            f"{_fmt_pm(d['cp2_starv_s']['mean'], d['cp2_starv_s']['ci95'])} & "
            f"{_fmt_pm(d['avg_batch_makespan_s']['mean'], d['avg_batch_makespan_s']['ci95'])} & "
            f"{d['contact_events']['mean']:.1f} & {d['wall_blocked_steps']['mean']:.1f} & "
            f"{d['mid_corridor_traversals']['mean']:.1f} \\\\"
        )
    t1_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    (tables_dir / "table_main.tex").write_text("\n".join(t1_lines) + "\n", encoding="utf-8")

    # Table 2: Controlled Ablations
    ab_order = [
        ("CT-SGNN", "BC+PPO", "CT-SGNN (Full, $T{=}4$)"),
        ("CT-SGNN (Reset)", "BC+PPO", "A1: Reset-Every-Epoch"),
        ("CT-SGNN (No-Decay)", "BC+PPO", "A1: No-Decay ($\\tau_m{=}\\infty$)"),
        ("CT-SGNN (No-Homeo)", "BC+PPO", "A2: No Homeostasis ($\\lambda_h{=}0$)"),
        ("CT-SGNN (T=1)", "BC+PPO", "A3: $T_{\\text{sub}}{=}1$"),
        ("CT-SGNN (T=2)", "BC+PPO", "A3: $T_{\\text{sub}}{=}2$"),
        ("CT-SGNN (T=8)", "BC+PPO", "A3: $T_{\\text{sub}}{=}8$"),
    ]
    t2_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Controlled ablation study on unseen test shifts (mean $\\pm$ 95\\% CI).}",
        "\\label{tab:ablations}",
        "\\small",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Variant & Deliv. (\\%) & Total Starv. (s) & Rate $\\bar{S}$ & Teach. Agr. (\\%) \\\\",
        "\\midrule",
    ]
    for pol, stg, label in ab_order:
        if (pol, stg) not in nom_groups:
            continue
        k = f"{pol} ({stg})"
        d = summary["nominal"][k]
        agr = d["teacher_top1_agreement"]["mean"] * 100.0 if not math.isnan(d["teacher_top1_agreement"]["mean"]) else float("nan")
        agr_s = f"{agr:.1f}" if not math.isnan(agr) else "--"
        rate_s = f"{d['mean_spike_rate']['mean']:.3f}" if not math.isnan(d["mean_spike_rate"]["mean"]) else "--"
        t2_lines.append(
            f"{label} & {d['delivery_rate']['mean']*100:.1f} & "
            f"{_fmt_pm(d['total_starv_s']['mean'], d['total_starv_s']['ci95'], 1)} & "
            f"{rate_s} & {agr_s} \\\\"
        )
    t2_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (tables_dir / "table_ablations.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")

    # Table 3: Generalization
    t3_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Zero-shot generalization across fleet sizes and stress workloads (Total Starvation, s).}",
        "\\label{tab:generalization}",
        "\\small",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Scenario & Greedy & Dense-GNN & CT-SGNN & Teacher \\\\",
        "\\midrule",
    ]
    scen_labels = [
        ("nominal", "Nominal ($N{=}6, B{=}5$)"),
        ("fleet_4", "Smaller Fleet ($N{=}4$)"),
        ("fleet_8", "Larger Fleet ($N{=}8$)"),
        ("tight_deadlines", "Tight W2 ($16$\\,s)"),
        ("extended_8batches", "Extended ($B{=}8$)"),
    ]
    for s_key, s_lbl in scen_labels:
        sd = summary["generalization"].get(s_key, {})
        if not sd:
            continue
        vals = [
            f"{sd[p]['total_starv_s']['mean']:.1f}" if p in sd else "--"
            for p in ("Greedy", "Dense-GNN", "CT-SGNN", "Teacher")
        ]
        t3_lines.append(f"{s_lbl} & {' & '.join(vals)} \\\\")
    t3_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (tables_dir / "table_generalization.tex").write_text("\n".join(t3_lines) + "\n", encoding="utf-8")

    # Table 4: Energy & Latency
    if ops_json:
        er = ops_json["energy_ratios"]
        t4_lines = [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{Synaptic operation energy estimates (45\\,nm) and deployment latency.}",
            "\\label{tab:energy}",
            "\\small",
            "\\begin{tabular}{lr}",
            "\\toprule",
            "Metric & Value \\\\",
            "\\midrule",
            f"Mean firing rate $\\bar{{S}}$ & {ops_json['measured_firing_rates']['overall_mean']:.4f} \\\\",
            f"Optimistic synaptic upper bound savings & {er['optimistic_savings_pct']:.1f}\\% \\\\",
            f"Spiking SAGE-core savings (incl. sub-step 1 MACs) & {er['spiking_sage_core_savings_pct']:.1f}\\% \\\\",
            f"End-to-end hybrid energy ratio (CT-SGNN / Dense) & {er['hybrid_end_to_end_ratio']:.2f}$\\times$ \\\\",
        ]
        if "onnx_cpu_1t_sgnn" in lat_json:
            t4_lines.append(f"ONNX Runtime 1-thread CPU latency (mean / p95) & {lat_json['onnx_cpu_1t_sgnn']['mean_ms']:.2f} / {lat_json['onnx_cpu_1t_sgnn']['p95_ms']:.2f}\\,ms \\\\")
            t4_lines.append(f"ONNX vs. PyTorch max $|\\Delta|$ & {lat_json['onnx_max_abs_diff']:.2e} \\\\")
        if "pytorch_cpu_1t_sgnn" in lat_json:
            t4_lines.append(f"PyTorch 1-thread CPU latency (CT-SGNN / Dense) & {lat_json['pytorch_cpu_1t_sgnn']['mean_ms']:.2f} / {lat_json['pytorch_cpu_1t_dense']['mean_ms']:.2f}\\,ms \\\\")
        t4_lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (tables_dir / "table_energy_deploy.tex").write_text("\n".join(t4_lines) + "\n", encoding="utf-8")

    # 3. Generate Publication Figures
    # Fig 1: Widened Layout & Trajectories (proving middle-corridor usage & clean DC turns)
    if traj_json:
        wm = WorldMap()
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
        for ax, pname in zip(axes, ("Greedy", "CT-SGNN")):
            ax.set_xlim(-0.2, wm.width_m + 0.2)
            ax.set_ylim(-0.2, wm.height_m + 0.2)
            ax.set_aspect("equal")
            for ob in wm.obstacles:
                ax.add_patch(patches.Rectangle((ob.min_x, ob.min_y), ob.size[0], ob.size[1], facecolor="#94a3b8" if not args.dark else "#334155", edgecolor="#475569", lw=0.7))
            # Highlight DC
            ax.add_patch(patches.Rectangle((5.45, 0.45), 1.80, 1.20, facecolor="#fbbf24", alpha=0.18, edgecolor="#d97706", ls="--", lw=1.2))
            ax.text(6.35, 1.72, "DC (cap=2)", color="#d97706", fontsize=7.5, ha="center", fontweight="bold")
            # Plot trajectories
            if pname in traj_json:
                frames = traj_json[pname]["frames"]
                r_colors = ["#0284c7", "#059669", "#d97706", "#e11d48", "#7c3aed", "#ea580c"]
                for rid in range(6):
                    xs = [fr["xy"][str(rid)][0] for fr in frames if str(rid) in fr["xy"]]
                    ys = [fr["xy"][str(rid)][1] for fr in frames if str(rid) in fr["xy"]]
                    ax.plot(xs, ys, color=r_colors[rid], lw=1.0, alpha=0.55)
            ax.set_title(f"{pname} Trajectories (12.6m × 5.0m, r=0.16m)", fontweight="bold")
            ax.set_xlabel("X (m)")
            ax.set_ylabel("Y (m)")
        fig.tight_layout()
        _save_fig(fig, figs_dir / "fig1_layout_trajectories")

    # Fig 2: Main Benchmark Bar Chart
    bar_policies = [
        ("Greedy", "baseline", "Greedy", "#e11d48"),
        ("CT-SGNN", "BC+PPO", "CT-SGNN\n(Ours)", "#0284c7"),
        ("Dense-GNN", "BC+PPO", "Dense-GNN\n(Ablation)", "#d97706"),
        ("Teacher", "baseline", "Hungarian\nTeacher", "#059669"),
    ]
    avail_bars = [b for b in bar_policies if (b[0], b[1]) in nom_groups]
    if avail_bars:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
        panel_specs = [
            ("total_starv_s", "Total Starvation (s) ↓"),
            ("cp2_starv_s", "Wave-2 (CP2) Starvation (s) ↓"),
            ("contact_events", "Distinct Contact Events ↓"),
        ]
        x = np.arange(len(avail_bars))
        for ax, (m_key, title) in zip(axes, panel_specs):
            means, cis, labels, cols = [], [], [], []
            for pol, stg, lbl, col in avail_bars:
                k = f"{pol} ({stg})" if stg != "baseline" else pol
                d = summary["nominal"][k][m_key]
                means.append(d["mean"])
                cis.append(d["ci95"])
                labels.append(lbl)
                cols.append(col)
            bars = ax.bar(x, means, yerr=cis, capsize=4, width=0.58, color=cols, edgecolor=pal["text"], lw=0.6)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8.5)
            ax.set_title(title, fontweight="bold")
            ax.grid(axis="y", ls="--", alpha=0.5)
            for b, v, c in zip(bars, means, cis):
                ax.text(b.get_x() + b.get_width() / 2, v + c + max(means) * 0.03, f"{v:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        fig.tight_layout()
        _save_fig(fig, figs_dir / "fig2_main_benchmark")

    # Fig 3: Multi-Seed Training Curves (BC Loss + Val Starvation & PPO Validation Trajectory)
    if train_rows:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        for vname, col in [("CT-SGNN", "#0284c7"), ("Dense-GNN", "#d97706")]:
            bc_v = [r for r in train_rows if r["variant"] == vname and r["stage"] == "BC"]
            if bc_v:
                steps = sorted({int(r["step"]) for r in bc_v})
                m_loss = [np.mean([r["loss"] for r in bc_v if int(r["step"]) == s]) for s in steps]
                s_loss = [np.std([r["loss"] for r in bc_v if int(r["step"]) == s]) for s in steps]
                axes[0].plot(steps, m_loss, marker="o", color=col, label=f"{vname} BC CE")
                axes[0].fill_between(steps, np.array(m_loss) - np.array(s_loss), np.array(m_loss) + np.array(s_loss), color=col, alpha=0.18)

            ppo_v = [r for r in train_rows if r["variant"] == vname and r["stage"] == "PPO"]
            if ppo_v:
                steps = sorted({int(r["step"]) for r in ppo_v})
                m_st = [np.mean([r["val_total_starv_s"] for r in ppo_v if int(r["step"]) == s]) for s in steps]
                s_st = [np.std([r["val_total_starv_s"] for r in ppo_v if int(r["step"]) == s]) for s in steps]
                axes[1].plot(steps, m_st, marker="s", color=col, label=f"{vname} Val Starv.")
                axes[1].fill_between(steps, np.array(m_st) - np.array(s_st), np.array(m_st) + np.array(s_st), color=col, alpha=0.18)
        axes[0].set_title("Stage 1: Behavior Cloning Loss (Mean ± Std)", fontweight="bold")
        axes[0].set_xlabel("BC Epoch")
        axes[0].set_ylabel("Cross-Entropy Loss")
        axes[0].grid(True, ls="--", alpha=0.4)
        axes[0].legend()
        axes[1].set_title("Stage 2: PPO Disjoint Validation Starvation", fontweight="bold")
        axes[1].set_xlabel("PPO Update")
        axes[1].set_ylabel("Validation Total Starvation (s)")
        axes[1].grid(True, ls="--", alpha=0.4)
        axes[1].legend()
        fig.tight_layout()
        _save_fig(fig, figs_dir / "fig3_training_curves")

    # Fig 4: SNN Spiking Dynamics & Energy Breakdown
    ct_telem = [r for r in telem_rows if r.get("variant") == "CT-SGNN"]
    if ct_telem and ops_json:
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
        # (a) Per-module firing rates
        l1_rates = [ops_json["measured_firing_rates"]["layer1"][k] for k in ("robot", "task", "station", "roadmap")]
        l2_rates = [ops_json["measured_firing_rates"]["layer2"][k] for k in ("robot", "task", "station", "roadmap")]
        x = np.arange(4)
        axes[0].bar(x - 0.18, l1_rates, width=0.35, color="#0284c7", label="LIF Layer 1")
        axes[0].bar(x + 0.18, l2_rates, width=0.35, color="#7c3aed", label="LIF Layer 2")
        axes[0].axhline(0.15, color="#e11d48", ls="--", lw=1.2, label="Target S*=0.15")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(["Robot", "Task", "Intake", "Road"])
        axes[0].set_ylabel("Mean Firing Rate")
        axes[0].set_title("(a) Per-Population Firing Rates", fontweight="bold")
        axes[0].legend(fontsize=7.5)
        axes[0].grid(axis="y", ls="--", alpha=0.4)

        # (b) CT-Membrane decay vs dt_k
        dts = [r["dt_k"] for r in ct_telem]
        pre_n = [r["pre_norm_mem2_robot"] for r in ct_telem]
        post_n = [r["post_norm_mem2_robot"] for r in ct_telem]
        axes[1].scatter(dts, pre_n, s=14, alpha=0.55, color="#d97706", label="Decayed Pre U(t⁻)")
        axes[1].scatter(dts, post_n, s=14, alpha=0.55, color="#0284c7", label="Post U(t⁺)")
        axes[1].set_xlabel("Inter-Event Interval Δt_k (s)")
        axes[1].set_ylabel("Robot Membrane Norm ||U||₂")
        axes[1].set_title("(b) Continuous-Time Membrane Dynamics", fontweight="bold")
        axes[1].legend(fontsize=7.5)
        axes[1].grid(True, ls="--", alpha=0.4)

        # (c) Honest Energy Breakdown
        er = ops_json["energy_ratios"]
        e_labels = ["Optimistic\nSynaptic", "Spiking SAGE\nCore", "Hybrid\nEnd-to-End", "Dense-GNN\nBaseline"]
        e_vals = [
            er["optimistic_synaptic_upper_bound_ratio"],
            er["spiking_sage_core_ratio"],
            er["hybrid_end_to_end_ratio"],
            1.0,
        ]
        e_cols = ["#059669", "#0284c7", "#d97706", "#64748b"]
        bars = axes[2].bar(np.arange(4), e_vals, color=e_cols, width=0.55, edgecolor=pal["text"], lw=0.6)
        axes[2].axhline(1.0, color="#64748b", ls=":", lw=1.0)
        axes[2].set_xticks(np.arange(4))
        axes[2].set_xticklabels(e_labels, fontsize=7.5)
        axes[2].set_ylabel("Relative Energy (vs Dense-GNN = 1.0)")
        axes[2].set_title("(c) Honest 45nm Energy Accounting", fontweight="bold")
        axes[2].grid(axis="y", ls="--", alpha=0.4)
        for b, v in zip(bars, e_vals):
            axes[2].text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}×", ha="center", fontsize=8, fontweight="bold")

        fig.tight_layout()
        _save_fig(fig, figs_dir / "fig4_snn_dynamics_energy")

    # Fig 5: Controlled Ablations & T_sub Pareto
    t_variants = [
        (1, ("CT-SGNN (T=1)", "BC+PPO")),
        (2, ("CT-SGNN (T=2)", "BC+PPO")),
        (4, ("CT-SGNN", "BC+PPO")),
        (8, ("CT-SGNN (T=8)", "BC+PPO")),
    ]
    avail_t = [(t, k) for t, k in t_variants if k in nom_groups]
    if len(avail_t) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
        # Left: Persistence & Homeostasis bars
        ab_bars = [
            ("Full CT-SGNN", ("CT-SGNN", "BC+PPO"), "#0284c7"),
            ("Reset", ("CT-SGNN (Reset)", "BC+PPO"), "#7c3aed"),
            ("No-Decay", ("CT-SGNN (No-Decay)", "BC+PPO"), "#ea580c"),
            ("No-Homeo", ("CT-SGNN (No-Homeo)", "BC+PPO"), "#e11d48"),
        ]
        ab_avail = [b for b in ab_bars if b[1] in nom_groups]
        if ab_avail:
            ax = axes[0]
            x = np.arange(len(ab_avail))
            ms = [summary["nominal"][f"{k[0]} ({k[1]})"]["total_starv_s"]["mean"] for _, k, _ in ab_avail]
            cs = [summary["nominal"][f"{k[0]} ({k[1]})"]["total_starv_s"]["ci95"] for _, k, _ in ab_avail]
            ax.bar(x, ms, yerr=cs, capsize=4, color=[c for _, _, c in ab_avail], width=0.55)
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for lbl, _, _ in ab_avail], fontsize=8.5)
            ax.set_ylabel("Total Starvation (s) ↓")
            ax.set_title("(a) Persistence & Homeostasis Ablations", fontweight="bold")
            ax.grid(axis="y", ls="--", alpha=0.4)

        # Right: T_sub Pareto
        ax = axes[1]
        ts_x = [t for t, _ in avail_t]
        st_y = [summary["nominal"][f"{k[0]} ({k[1]})"]["total_starv_s"]["mean"] for _, k in avail_t]
        st_c = [summary["nominal"][f"{k[0]} ({k[1]})"]["total_starv_s"]["ci95"] for _, k in avail_t]
        ax.errorbar(ts_x, st_y, yerr=st_c, marker="o", capsize=4, color="#0284c7", lw=2.0)
        ax.set_xticks(ts_x)
        ax.set_xlabel("Spiking Substeps T_sub")
        ax.set_ylabel("Total Starvation (s) ↓")
        ax.set_title("(b) Substeps T_sub Sensitivity", fontweight="bold")
        ax.grid(True, ls="--", alpha=0.4)

        fig.tight_layout()
        _save_fig(fig, figs_dir / "fig5_ablations")

    # Fig 6: Zero-Shot Fleet Scaling (N=4, 6, 8)
    if all(s in summary["generalization"] and summary["generalization"][s] for s in ("fleet_4", "nominal", "fleet_8")):
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        fleet_xs = [4, 6, 8]
        scen_keys = ["fleet_4", "nominal", "fleet_8"]
        for pname, col, mk in [("Greedy", "#e11d48", "^"), ("Dense-GNN", "#d97706", "s"), ("CT-SGNN", "#0284c7", "o"), ("Teacher", "#059669", "D")]:
            ys = [summary["generalization"][sk][pname]["total_starv_s"]["mean"] for sk in scen_keys if pname in summary["generalization"][sk]]
            cs = [summary["generalization"][sk][pname]["total_starv_s"]["ci95"] for sk in scen_keys if pname in summary["generalization"][sk]]
            if len(ys) == 3:
                ax.errorbar(fleet_xs, ys, yerr=cs, marker=mk, capsize=4, color=col, lw=2.0, label=pname)
        ax.set_xticks(fleet_xs)
        ax.set_xlabel("Fleet Size (Number of Robots N_r)")
        ax.set_ylabel("Total Intake Starvation (s) ↓")
        ax.set_title("Zero-Shot Fleet Size Generalization (Trained on N_r = 6)", fontweight="bold")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        _save_fig(fig, figs_dir / "fig6_generalization")

    print(f"Analysis complete! Outputs written to:\n  - {res_dir / 'stats_summary.json'}\n  - {tables_dir}\n  - {figs_dir}")


if __name__ == "__main__":
    main()
