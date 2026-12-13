# SCSS UPB AC Experiment Handoff (`v0.5`)

This handoff documents everything completed so far on the widened **12.6 m × 5.0 m** JTI warehouse layout (`r = 0.16 m`) and how to finish gathering the remaining experimental data on your local Windows PC.

## 1. What Is Already Done & Committed

### Map, Simulator, and Tests (verified: `24/24` pytest passed)
- **Layout widened:** `12.6 m × 5.0 m` (`v0.5/maps/factory_layout_jti.sdf`, `v0.5/maps/layout_jti_roadmap.json`).
- **Red-circled corner widened:** `wh_s_1 -> wh_s_w -> dc_e_wb` pinch expanded to **1.20 m** clearance.
- **Middle corridor (CP1–CP2):** now **bidirectional** (`p_n_mid <-> p_s_mid`) with dual lanes.
- **Robots 20% smaller:** `robot_radius = 0.16 m` (updated in `sim/command_interpreter.py`, `sim/dot_sim.py`, `sim/robot_controller.py`, `sim/colab_viz.py`, `test_window_v2.py`).
- **Metrics & ablations:** added `contact_events`, `wall_blocked_steps`, `deadhead_distance`, `mid_corridor_traversals`, charge metrics, and `persistence_mode` (`ct_decay` | `reset` | `no_decay`) in `sim/sgnn_orchestrator.py`.
- **Navigation fixes:** `_nearest_node` and `plan_path` in `sim/world_map.py`; pass-through-only bypass in `sim/robot_controller.py`; removed BLOCKED teleport hacks.

### Experiment & Analysis Scripts
- `v0.5/run_paper_experiments.py` — full single-process suite (updated to default to `torch.set_num_threads(1)` on CPU for a ~3.1× speedup).
- `v0.5/run_paper_shard.py` — atomic, resumable, parallel shard runner (`--mode cache-bc`, `--mode train-eval`, `--mode merge-finalize`, plus `--train-only` / `--eval-only`).
- `v0.5/analyze_paper_results.py` — Wilcoxon signed-rank + Holm-Bonferroni stats, IEEE LaTeX tables (`tables/`), and 300 DPI figures (`figures/` and `figures_slides/` with `--dark`).

### Completed Data in `v0.5/results/scss_upb_ac_final/`
Splits used (strictly disjoint):
- BC demos: seeds `1000..1039` (**40 shifts**, 731 steps, cached in `bc_demos.pkl`)
- Validation gating: seeds `8001..8008` (**8 shifts**)
- Held-out test (`nominal`): seeds `9001..9030` (**30 shifts**)
- OOD scenarios (`fleet_4`, `fleet_8`, `tight_deadlines`, `extended_8batches`): seeds `9101..9115` (**15 shifts** each)
- Training budget: `bc_epochs = 3`, `ppo_updates = 3`

Completed shards already committed:
- [x] **Baselines (180 rows in `raw_episodes.csv`):** `Greedy` and `Teacher` on all 5 scenarios (`100.0%` delivery, `0.0` wall-blocked).
  - Nominal (`N=6`): Greedy `532.2 s` | Teacher `466.5 s`
  - `fleet_4`: Greedy `884.9 s` | Teacher `757.9 s`
  - `fleet_8`: Greedy `324.3 s` | Teacher `280.8 s`
  - `tight_deadlines`: Greedy `539.3 s` | Teacher `489.7 s`
  - `extended_8batches`: Greedy `1241.3 s` | Teacher `988.3 s`
- [x] **`CT-SGNN` (all 5 seeds: `42, 101, 202, 303, 404`):** `100.0%` delivery & `0.0` contacts on every shift across all 5 scenarios!
  - Nominal: `493.8 s`, `483.7 s`, `486.5 s`, `486.2 s`, `484.5 s` (`rate = 0.151..0.182`)
  - `extended_8batches`: `1007.6 s`, `1040.2 s`, `1030.4 s`, `1032.7 s`, `1033.6 s`
- [x] **`Dense-GNN` (all 5 seeds: `42, 101, 202, 303, 404`):**
  - Nominal: `480.0 s`, `481.4 s`, `482.8 s`, `488.2 s`, `467.1 s` (`100.0%` delivery, `0.0` contacts)
  - `extended_8batches`: `1004.0 s`, `990.9 s`, `1029.4 s` (`97.6%` delivery!), `1033.9 s`, `986.6 s`
- [x] **Ablation `CT-SGNN (Reset)`:** seeds `42` (`490.6 s`, `rate=0.163`) and `101` (`483.1 s`, `rate=0.151`).

---

## 2. How to Resume on Your Local Windows PC (PowerShell)

```powershell
cd C:\Users\Andy\Desktop\SNN_BSA\SNN_BSA-main
git pull
cd v0.5
```

Set 1 thread per worker so parallel processes don't contend on OpenMP:
```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
```

### Option A: Finish the Remaining 16 Ablation Shards (reuses all committed results!)
`run_paper_shard.py` automatically skips any shard whose `*_raw.csv` and `*_train.csv` already exist. Run this loop (or split across multiple PowerShell windows to use multiple CPU cores in parallel):

```powershell
$abls = @(
  @("CT-SGNN (Reset)", 202),
  @("CT-SGNN (No-Decay)", 42), @("CT-SGNN (No-Decay)", 101), @("CT-SGNN (No-Decay)", 202),
  @("CT-SGNN (No-Homeo)", 42), @("CT-SGNN (No-Homeo)", 101), @("CT-SGNN (No-Homeo)", 202),
  @("CT-SGNN (T=1)", 42),      @("CT-SGNN (T=1)", 101),      @("CT-SGNN (T=1)", 202),
  @("CT-SGNN (T=2)", 42),      @("CT-SGNN (T=2)", 101),      @("CT-SGNN (T=2)", 202),
  @("CT-SGNN (T=8)", 42),      @("CT-SGNN (T=8)", 101),      @("CT-SGNN (T=8)", 202)
)
foreach ($item in $abls) {
  python -u run_paper_shard.py --mode train-eval --run-id scss_upb_ac_final --variant $item[0] --seed $item[1]
}
```

### Option B: Merge, Export ONNX, Compute Energy/Latency, and Generate All Tables & Figures
Once all 16 remaining shards finish:

```powershell
python -u run_paper_shard.py --mode merge-finalize --run-id scss_upb_ac_final --update-default-weights
python analyze_paper_results.py --results-dir results/scss_upb_ac_final
python analyze_paper_results.py --results-dir results/scss_upb_ac_final --dark
```

Outputs will be written to `v0.5/results/scss_upb_ac_final/`:
- `raw_episodes.csv`, `training_logs.csv`, `snn_telemetry.csv`
- `ops_energy_breakdown.json`, `latency_benchmark.json`, `trajectory_samples.json`, `stats_summary.json`
- `sgnn_jti_best.onnx` (and copied to `v0.5/weights/`)
- `tables/table_{main,ablations,generalization,energy_deploy}.tex`
- `figures/fig1..fig6.{pdf,png}` (paper theme)
- `figures_slides/fig1..fig6.{pdf,png}` (dark presentation theme)

### Option C: Full Larger Sweep From Scratch (if you want 200 BC episodes / 50 test seeds)
```powershell
python run_paper_experiments.py --run-id scss_upb_ac_large --update-default-weights
python analyze_paper_results.py --results-dir results/scss_upb_ac_large
python analyze_paper_results.py --results-dir results/scss_upb_ac_large --dark
```

## 3. Remaining Paper Steps After Data Is Merged
1. Integrate the generated LaTeX tables and exact Wilcoxon/CI numbers into `v0.5/paper/main.tex`.
2. Update map/robot constants in `v0.5/paper/main.tex` to **12.6 m × 5.0 m** and **r = 0.16 m**, and document the strictly disjoint seed splits.
3. Include the honest 45 nm energy accounting (`optimistic synaptic` vs `spiking SAGE-core` vs `end-to-end hybrid ratio`) and ONNX 1-thread CPU latency.
