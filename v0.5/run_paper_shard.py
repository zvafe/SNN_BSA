#!/usr/bin/env python3
"""Atomic, resumable, parallel shard runner for SCSS UPB AC paper experiments.

Imports all training/evaluation logic directly from run_paper_experiments.py
and writes per-shard CSVs so multiple CPU workers run concurrently without
file collisions or timeout risk.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

V05_DIR = Path(__file__).resolve().parent
if str(V05_DIR) not in sys.path:
    sys.path.insert(0, str(V05_DIR))

from run_paper_experiments import (
    _append_csv_rows,
    collect_snn_telemetry,
    collect_teacher_trajectories,
    compute_ops_energy_breakdown,
    export_and_benchmark_deployment,
    run_episode_detailed,
    set_seed,
    train_bc,
    train_ppo,
)
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
)
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator
from sim.world_map import WorldMap

VARIANT_SPECS: Dict[str, Dict[str, Any]] = {
    "CT-SGNN": dict(is_snn=True, model_kw=dict(num_substeps=4, persistence_mode="ct_decay"), lam_homeo=2.0, eval_ood=True, main=True),
    "Dense-GNN": dict(is_snn=False, model_kw=dict(), lam_homeo=0.0, eval_ood=True, main=True),
    "CT-SGNN (Reset)": dict(is_snn=True, model_kw=dict(num_substeps=4, persistence_mode="reset"), lam_homeo=2.0, eval_ood=False, main=False),
    "CT-SGNN (No-Decay)": dict(is_snn=True, model_kw=dict(num_substeps=4, persistence_mode="no_decay"), lam_homeo=2.0, eval_ood=False, main=False),
    "CT-SGNN (No-Homeo)": dict(is_snn=True, model_kw=dict(num_substeps=4, persistence_mode="ct_decay"), lam_homeo=0.0, eval_ood=False, main=False),
    "CT-SGNN (T=1)": dict(is_snn=True, model_kw=dict(num_substeps=1, persistence_mode="ct_decay"), lam_homeo=2.0, eval_ood=False, main=False),
    "CT-SGNN (T=2)": dict(is_snn=True, model_kw=dict(num_substeps=2, persistence_mode="ct_decay"), lam_homeo=2.0, eval_ood=False, main=False),
    "CT-SGNN (T=8)": dict(is_snn=True, model_kw=dict(num_substeps=8, persistence_mode="ct_decay"), lam_homeo=2.0, eval_ood=False, main=False),
}


def _slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
        .replace("=", "")
    )


def _setup_single_thread_cpu() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    return device


def _scenarios(test_seeds: List[int], ood_seeds: List[int]):
    return [
        ("nominal", dict(num_robots=6, num_batches=5, base_wave2_window=22.0, max_time=450.0), test_seeds),
        ("fleet_4", dict(num_robots=4, num_batches=5, base_wave2_window=22.0, max_time=450.0), ood_seeds),
        ("fleet_8", dict(num_robots=8, num_batches=5, base_wave2_window=22.0, max_time=450.0), ood_seeds),
        ("tight_deadlines", dict(num_robots=6, num_batches=5, base_wave2_window=16.0, max_time=450.0), ood_seeds),
        ("extended_8batches", dict(num_robots=6, num_batches=8, base_wave2_window=22.0, max_time=700.0), ood_seeds),
    ]


def cmd_cache_bc(args: argparse.Namespace) -> None:
    out_dir = V05_DIR / "results" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "bc_demos.pkl"
    world_map = WorldMap()
    trajectories = collect_teacher_trajectories(world_map, num_episodes=args.bc_episodes, start_seed=1000)
    with open(cache_path, "wb") as f:
        pickle.dump(trajectories, f)
    print(f"[Cache] Saved {len(trajectories)} BC trajectories to {cache_path}")


def cmd_train_eval(args: argparse.Namespace) -> None:
    device = _setup_single_thread_cpu()
    out_dir = V05_DIR / "results" / args.run_id
    ckpt_dir = out_dir / "checkpoints"
    shard_dir = out_dir / "shards"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    shard_dir.mkdir(parents=True, exist_ok=True)

    spec = VARIANT_SPECS[args.variant]
    slug = _slug(args.variant)
    tseed = args.seed
    raw_shard = shard_dir / f"{slug}_s{tseed}_raw.csv"
    train_shard = shard_dir / f"{slug}_s{tseed}_train.csv"
    if raw_shard.exists() and train_shard.exists() and not args.force:
        print(f"[Skip] Shard already exists: {args.variant} s={tseed}")
        return

    # Clear partial files on retry
    if not args.eval_only:
        for p in (raw_shard, train_shard):
            if p.exists():
                p.unlink()
    elif raw_shard.exists():
        raw_shard.unlink()

    with open(out_dir / "bc_demos.pkl", "rb") as f:
        trajectories = pickle.load(f)

    world_map = WorldMap()
    teacher_ref = HungarianTeacherOrchestrator()
    val_seeds = list(range(8001, 8001 + args.val_seeds_count))
    test_seeds = list(range(9001, 9001 + args.test_seeds_count))
    ood_seeds = list(range(9101, 9101 + args.ood_seeds_count))
    scenarios = _scenarios(test_seeds, ood_seeds)

    is_snn = bool(spec["is_snn"])
    lam_h = float(spec["lam_homeo"])
    set_seed(tseed)
    model = (
        SGNNOrchestratorNet(hidden_dim=64, **spec["model_kw"]).to(device)
        if is_snn
        else DenseGNNOrchestratorNet(hidden_dim=64).to(device)
    )
    bc_path = ckpt_dir / f"{slug}_s{tseed}_bc.pt"
    best_path = ckpt_dir / f"{slug}_s{tseed}_best.pt"

    t0 = time.perf_counter()
    if args.eval_only and bc_path.exists() and best_path.exists() and train_shard.exists():
        print(f"[Eval-Only] Reusing checkpoints and training log for {args.variant} s={tseed}")
    else:
        bc_logs, _ = train_bc(
            model,
            trajectories,
            world_map,
            val_seeds,
            device,
            bc_path,
            is_snn=is_snn,
            epochs=args.bc_epochs,
            lambda_homeo=lam_h,
            train_seed=tseed,
            variant_name=args.variant,
        )
        _append_csv_rows(train_shard, bc_logs)

        # Distinct rollout seed offset per variant/seed
        v_idx = list(VARIANT_SPECS.keys()).index(args.variant)
        seed_offset = v_idx * 10 + (tseed % 10)
        ppo_logs = train_ppo(
            model,
            bc_path,
            best_path,
            world_map,
            val_seeds,
            device,
            is_snn=is_snn,
            updates=args.ppo_updates,
            lambda_homeo=lam_h,
            train_seed=tseed,
            seed_offset_idx=seed_offset,
            variant_name=args.variant,
        )
        _append_csv_rows(train_shard, ppo_logs)
        if args.train_only:
            print(f"[Trained] {args.variant} s={tseed} in {(time.perf_counter()-t0)/60:.1f} min -> {train_shard.name}")
            return

    stages = [("BC", bc_path, False), ("BC+PPO", best_path, bool(spec["eval_ood"]))] if spec["main"] else [("BC+PPO", best_path, False)]
    all_raw: List[Dict[str, Any]] = []
    for stage_lbl, wpath, eval_ood in stages:
        model.load_state_dict(torch.load(wpath, map_location=device, weights_only=True))
        model.eval()
        pol = SGNNOrchestratorPolicy(model, device=device, deterministic=True)
        for scen_name, kw, s_list in scenarios:
            if scen_name != "nominal" and not eval_ood:
                continue
            rows = []
            for s in s_list:
                row, _ = run_episode_detailed(
                    world_map,
                    pol,
                    s,
                    track_rates=is_snn,
                    measure_teacher_agreement=(scen_name == "nominal"),
                    teacher_ref=teacher_ref,
                    record_trajectory=False,
                    **kw,
                )
                row.update({
                    "policy": args.variant,
                    "stage": stage_lbl,
                    "train_seed": tseed,
                    "scenario": scen_name,
                })
                rows.append(row)
            all_raw.extend(rows)
            print(
                f"  EVAL {args.variant:<18} ({stage_lbl:<6}, s={tseed}) [{scen_name:<17}] "
                f"deliv={np.mean([r['delivery_rate'] for r in rows])*100:5.1f}% "
                f"starv={np.mean([r['total_starv_s'] for r in rows]):6.1f}s "
                f"contacts={np.mean([r['contact_events'] for r in rows]):4.1f} "
                f"rate={np.nanmean([r['mean_spike_rate'] for r in rows]):.3f}"
            )
    _append_csv_rows(raw_shard, all_raw)
    print(f"[Done] {args.variant} s={tseed} in {(time.perf_counter()-t0)/60:.1f} min -> {raw_shard.name}")


def _read_csv_rows(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cmd_merge_finalize(args: argparse.Namespace) -> None:
    device = _setup_single_thread_cpu()
    out_dir = V05_DIR / "results" / args.run_id
    ckpt_dir = out_dir / "checkpoints"
    shard_dir = out_dir / "shards"
    world_map = WorldMap()

    # Keep existing baseline rows from raw_episodes.csv
    raw_csv = out_dir / "raw_episodes.csv"
    baseline_rows: List[Dict[str, Any]] = []
    if raw_csv.exists():
        for r in _read_csv_rows(raw_csv):
            if r.get("stage") == "baseline":
                baseline_rows.append(r)
    print(f"[Merge] Keeping {len(baseline_rows)} baseline rows")

    merged_raw = list(baseline_rows)
    for p in sorted(shard_dir.glob("*_raw.csv")):
        merged_raw.extend(_read_csv_rows(p))
    merged_train: List[Dict[str, Any]] = []
    for p in sorted(shard_dir.glob("*_train.csv")):
        merged_train.extend(_read_csv_rows(p))

    def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(raw_csv, merged_raw)
    _write_csv(out_dir / "training_logs.csv", merged_train)
    print(f"[Merge] Wrote {len(merged_raw)} raw rows and {len(merged_train)} training rows")

    # Save updated config.json matching actual run parameters
    test_seeds = list(range(9001, 9001 + args.test_seeds_count))
    ood_seeds = list(range(9101, 9101 + args.ood_seeds_count))
    val_seeds = list(range(8001, 8001 + args.val_seeds_count))
    telem_seeds = list(range(9001, 9011))
    config = {
        "run_id": args.run_id,
        "timestamp": datetime.now().isoformat(),
        "device": str(device),
        "gpu_name": "CPU (2-core, 1-thread/worker)",
        "map_size_m": [world_map.width_m, world_map.height_m],
        "robot_radius_m": 0.16,
        "train_seeds": [42, 101, 202, 303, 404],
        "ablation_seeds": [42, 101, 202],
        "bc_episodes": args.bc_episodes,
        "bc_epochs": args.bc_epochs,
        "ppo_updates": args.ppo_updates,
        "val_seeds": [val_seeds[0], val_seeds[-1]],
        "test_seeds": [test_seeds[0], test_seeds[-1]],
        "ood_seeds": [ood_seeds[0], ood_seeds[-1]],
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # SNN neuro-telemetry & honest energy accounting
    lead_sgnn_path = ckpt_dir / "ct_sgnn_s42_best.pt"
    lead_dense_path = ckpt_dir / "dense_gnn_s42_best.pt"
    lead_sgnn = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
    lead_sgnn.load_state_dict(torch.load(lead_sgnn_path, map_location=device, weights_only=True))
    telem_rows = collect_snn_telemetry(world_map, lead_sgnn, device, telem_seeds, variant_name="CT-SGNN")
    no_homeo_path = ckpt_dir / "ct_sgnn_no_homeo_s42_best.pt"
    if no_homeo_path.exists():
        nh_model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
        nh_model.load_state_dict(torch.load(no_homeo_path, map_location=device, weights_only=True))
        telem_rows.extend(collect_snn_telemetry(world_map, nh_model, device, telem_seeds, variant_name="CT-SGNN (No-Homeo)"))
    _write_csv(out_dir / "snn_telemetry.csv", telem_rows)

    lead_dense = DenseGNNOrchestratorNet(hidden_dim=64).to(torch.device("cpu"))
    lead_dense.load_state_dict(torch.load(lead_dense_path, map_location="cpu", weights_only=True))
    ops_breakdown = compute_ops_energy_breakdown(world_map, lead_sgnn.cpu(), lead_dense, [r for r in telem_rows if r["variant"] == "CT-SGNN"])
    with open(out_dir / "ops_energy_breakdown.json", "w", encoding="utf-8") as f:
        json.dump(ops_breakdown, f, indent=2)

    # ONNX export & latency benchmark
    onnx_path = out_dir / "sgnn_jti_best.onnx"
    lat_bench = export_and_benchmark_deployment(world_map, lead_sgnn_path, lead_dense_path, onnx_path, n_runs=400)
    with open(out_dir / "latency_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(lat_bench, f, indent=2)

    # Trajectory samples for fig1 (Greedy, Teacher, CT-SGNN s=42 on last test seed)
    sample_seed = test_seeds[-1]
    traj_records: Dict[str, Any] = {}
    for name, orch in [
        ("Greedy", GreedyDotOrchestrator()),
        ("Teacher", HungarianTeacherOrchestrator()),
        ("CT-SGNN", SGNNOrchestratorPolicy(lead_sgnn.to(device).eval(), device=device, deterministic=True)),
    ]:
        _, traj = run_episode_detailed(
            world_map, orch, sample_seed, num_robots=6, num_batches=5, base_wave2_window=22.0, max_time=450.0, record_trajectory=True
        )
        if traj is not None:
            traj_records[name] = {"seed": sample_seed, "frames": traj}
    with open(out_dir / "trajectory_samples.json", "w", encoding="utf-8") as f:
        json.dump(traj_records, f)

    # Update default weights for test_window_v2.py
    if args.update_default_weights:
        wdir = V05_DIR / "weights"
        wdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ckpt_dir / "ct_sgnn_s42_bc.pt", wdir / "sgnn_jti_bc.pt")
        shutil.copyfile(lead_sgnn_path, wdir / "sgnn_jti_best.pt")
        shutil.copyfile(ckpt_dir / "dense_gnn_s42_bc.pt", wdir / "dense_jti_bc.pt")
        shutil.copyfile(lead_dense_path, wdir / "dense_jti_best.pt")
        if onnx_path.exists():
            shutil.copyfile(onnx_path, wdir / "sgnn_jti_best.onnx")
        print(f"[Weights] Updated default checkpoints in {wdir}")

    print(f"=== Finalized {out_dir} ===")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, default="scss_upb_ac_final")
    parser.add_argument("--mode", choices=["cache-bc", "train-eval", "merge-finalize"], required=True)
    parser.add_argument("--variant", choices=list(VARIANT_SPECS.keys()), default="CT-SGNN")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bc-episodes", type=int, default=40)
    parser.add_argument("--bc-epochs", type=int, default=3)
    parser.add_argument("--ppo-updates", type=int, default=3)
    parser.add_argument("--val-seeds-count", type=int, default=8)
    parser.add_argument("--test-seeds-count", type=int, default=30)
    parser.add_argument("--ood-seeds-count", type=int, default=15)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--update-default-weights", action="store_true")
    args = parser.parse_args()

    if args.mode == "cache-bc":
        cmd_cache_bc(args)
    elif args.mode == "train-eval":
        cmd_train_eval(args)
    elif args.mode == "merge-finalize":
        cmd_merge_finalize(args)


if __name__ == "__main__":
    main()
