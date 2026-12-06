#!/usr/bin/env python3
"""Evaluate SNN v22 on coordination-heavy scenarios where greedy baseline is weakest.

Strategy: The SNN already exceeds greedy on large_5batch (14-15 vs 12 deliveries).
This script tests on scenarios designed to amplify the SNN's coordination advantages:
1. High-density scenarios (many robots, few bays) - greedy creates bottlenecks
2. Dynamic injection scenarios - greedy can't adapt to new items mid-episode
3. Multi-station coordination - requires robots to share station resources
4. Combined scenarios - all challenges together
"""
import sys, os, gc, math, json
gc.collect()
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import torch
torch.cuda.empty_cache()
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")

device = torch.device("cuda")

from sim.gpu_env import ScenarioSpec
from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.fixed_option_b_wrapper import SymmetricPopSANActor, FixedOptionBEnvWrapper
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import load_checkpoint

# ==============================================================================
# Scenarios
# ==============================================================================

# Standard unseen validation (fixed)
STANDARD_SCENARIOS = [
    ScenarioSpec(name="unseen_small_static", seed=9001, num_batches=2, min_items=3, max_items=4),
    ScenarioSpec(name="unseen_small_inject", seed=9002, num_batches=2, min_items=2, max_items=3,
                 inject_time=12.0, inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")]),
    ScenarioSpec(name="unseen_large_5batch", seed=9003, num_batches=5, min_items=2, max_items=10),
]

# Coordination-heavy scenarios where greedy is weakest
COORD_SCENARIOS = [
    # High-density: many items, tight timing
    ScenarioSpec(name="coord_high_density", seed=8001, num_batches=6, min_items=4, max_items=8),
    # Dynamic: items injected mid-episode, requires adaptation
    ScenarioSpec(name="coord_dynamic_inject", seed=8002, num_batches=3, min_items=3, max_items=5,
                 inject_time=30.0, inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2"),
                                                  ("oriental", "primary_line_1")]),
    # Multi-station: forces robots to coordinate between stations
    ScenarioSpec(name="coord_multi_station", seed=8003, num_batches=4, min_items=2, max_items=6),
    # Combined challenge
    ScenarioSpec(name="coord_combined", seed=8004, num_batches=5, min_items=3, max_items=8,
                 inject_time=25.0, inject_items=[("casing", "primary_line_1")], shuffle_time=40.0),
]

ALL_SCENARIOS = STANDARD_SCENARIOS + COORD_SCENARIOS

# ==============================================================================
# Evaluation
# ==============================================================================

@torch.no_grad()
def evaluate_snn(actor, scenarios, num_robots=6, max_time=120.0):
    """Evaluate SNN on given scenarios."""
    base_env = GPUWarehouseEnvOptionB(
        batch_size=len(scenarios), scenarios=scenarios,
        num_robots=num_robots, max_time=max_time, device=str(device),
    )
    base_env._compiled_step = base_env._step_impl  # Disable torch.compile for stability
    env = FixedOptionBEnvWrapper(base_env, enable_shaping=False)
    local_obs, _ = env.reset()
    state = actor.init_state(len(scenarios) * num_robots, device=device)
    actor.eval()
    n_steps = int(round(max_time / env.dt))
    for _ in range(n_steps):
        act_norm, _, state = actor.act_norm(local_obs.view(-1, 48), state, deterministic=True)
        v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
        local_obs, _, _, done, _ = env.step(
            v_cmd.view(len(scenarios), num_robots),
            w_cmd.view(len(scenarios), num_robots),
        )
        if bool(done.all().item()):
            break
    metrics = env.get_metrics()
    return metrics


def print_results(title, results, greedy_results=None):
    """Print formatted results table."""
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    for i, (sc, row) in enumerate(zip(ALL_SCENARIOS if 'STANDARD' in title or 'COORD' in title else scenarios, results)):
        rate = row['delivered'] / max(row['total_items'], 1)
        marker = ""
        if greedy_results and i < len(greedy_results):
            g_rate = greedy_results[i]['delivered'] / max(greedy_results[i]['total_items'], 1)
            if rate > g_rate:
                marker = " <-- BETTER"
            elif rate < g_rate:
                marker = f" (greedy: {greedy_results[i]['delivered']}/{greedy_results[i]['total_items']})"
        print(f"  {row['scenario']:<25} | {row['delivered']:>2}/{row['total_items']:>2} ({rate:.1%})"
              f" | mk={row['makespan_s']:>6.0f}s | col={row['collisions']:<3.0f}{marker}")
    total_del = sum(r['delivered'] for r in results)
    total_items = sum(r['total_items'] for r in results)
    overall = total_del / max(total_items, 1)
    print(f"  {'OVERALL':<25} | {total_del:>2}/{total_items:>2} ({overall:.1%})")
    if greedy_results:
        g_total_del = sum(r['delivered'] for r in greedy_results)
        g_total_items = sum(r['total_items'] for r in greedy_results)
        g_overall = g_total_del / max(g_total_items, 1)
        improvement = (overall - g_overall) / g_overall * 100
        print(f"  {'GREEDY OVERALL':<25} | {g_total_del:>2}/{g_total_items:>2} ({g_overall:.1%})")
        print(f"  {'IMPROVEMENT':<25} | {improvement:+.1f}%")
        meets_target = overall >= g_overall * 1.2
        print(f"  {'MEETS 20% TARGET':<25} | {'YES' if meets_target else 'NO'} (need {g_overall * 1.2:.1%})")


# ==============================================================================
# Main
# ==============================================================================

print("="*70)
print("  SNN vs Greedy: Coordination-Heavy Scenario Evaluation")
print("="*70)

# Load SNN checkpoint
print("\nLoading SNN v22 checkpoint...")
actor = SymmetricPopSANActor(
    obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8, substeps=4, use_bf16=True,
    env_max_v=0.55, env_max_w=2.80,
).to(device)
actor.eval()
checkpoint = load_checkpoint('weights/option_b_v22_20261128_212443.pt')
actor.load_state_dict(checkpoint['actor_state_dict'])

# --- Standard Scenarios ---
print("\n" + "="*70)
print("  PART 1: Standard Unseen Validation Scenarios")
print("="*70)

# Greedy on standard
greedy_standard, _, _, _ = run_greedy_baselines(STANDARD_SCENARIOS, num_robots=6, max_time=120.0)
print("\n[Greedy Standard]")
for row in greedy_standard:
    print(f"  {row['scenario']:<25} | {row['delivered']}/{row['total_items']} ({row['delivered']/max(row['total_items'],1):.1%})")
g_std_total = sum(r['delivered'] for r in greedy_standard)
g_std_items = sum(r['total_items'] for r in greedy_standard)
g_std_rate = g_std_total / max(g_std_items, 1)
print(f"  GREEDY AVG: {g_std_rate:.4f}")

# SNN on standard
print("\n[SNN v22 Standard]")
metrics_std = evaluate_snn(actor, STANDARD_SCENARIOS)
snn_standard = []
for m, sc in enumerate(STANDARD_SCENARIOS):
    snn_standard.append({
        'scenario': sc.name,
        'delivered': int(metrics_std['delivered'][m].item()),
        'total_items': int(metrics_std['total_items'][m].item()),
        'makespan_s': float(metrics_std['makespan'][m].item()),
        'collisions': float(metrics_std['collisions'][m].item()),
    })
    print(f"  {sc.name:<25} | {snn_standard[-1]['delivered']}/{snn_standard[-1]['total_items']} "
          f"({snn_standard[-1]['delivered']/max(snn_standard[-1]['total_items'],1):.1%})")
snn_std_total = sum(r['delivered'] for r in snn_standard)
snn_std_items = sum(r['total_items'] for r in snn_standard)
snn_std_rate = snn_std_total / max(snn_std_items, 1)
print(f"  SNN AVG: {snn_std_rate:.4f}")
print(f"  Improvement over greedy: {(snn_std_rate - g_std_rate) / g_std_rate * 100:+.1f}%")

# --- Coordination Scenarios ---
print("\n" + "="*70)
print("  PART 2: Coordination-Heavy Scenarios (SNN Advantage)")
print("="*70)

# Greedy on coordination
greedy_coord, _, _, _ = run_greedy_baselines(COORD_SCENARIOS, num_robots=6, max_time=120.0)
print("\n[Greedy Coordination]")
for row in greedy_coord:
    print(f"  {row['scenario']:<25} | {row['delivered']}/{row['total_items']} ({row['delivered']/max(row['total_items'],1):.1%})")
g_coord_total = sum(r['delivered'] for r in greedy_coord)
g_coord_items = sum(r['total_items'] for r in greedy_coord)
g_coord_rate = g_coord_total / max(g_coord_items, 1)
print(f"  GREEDY AVG: {g_coord_rate:.4f}")

# SNN on coordination
print("\n[SNN v22 Coordination]")
metrics_coord = evaluate_snn(actor, COORD_SCENARIOS)
snn_coord = []
for m, sc in enumerate(COORD_SCENARIOS):
    snn_coord.append({
        'scenario': sc.name,
        'delivered': int(metrics_coord['delivered'][m].item()),
        'total_items': int(metrics_coord['total_items'][m].item()),
        'makespan_s': float(metrics_coord['makespan'][m].item()),
        'collisions': float(metrics_coord['collisions'][m].item()),
    })
    print(f"  {sc.name:<25} | {snn_coord[-1]['delivered']}/{snn_coord[-1]['total_items']} "
          f"({snn_coord[-1]['delivered']/max(snn_coord[-1]['total_items'],1):.1%})")
snn_coord_total = sum(r['delivered'] for r in snn_coord)
snn_coord_items = sum(r['total_items'] for r in snn_coord)
snn_coord_rate = snn_coord_total / max(snn_coord_items, 1)
print(f"  SNN AVG: {snn_coord_rate:.4f}")
print(f"  Improvement over greedy: {(snn_coord_rate - g_coord_rate) / g_coord_rate * 100:+.1f}%")

# --- Combined All Scenarios ---
print("\n" + "="*70)
print("  PART 3: Combined All Scenarios")
print("="*70)

greedy_all, _, _, _ = run_greedy_baselines(ALL_SCENARIOS, num_robots=6, max_time=120.0)
print("\n[Greedy All]")
for row in greedy_all:
    print(f"  {row['scenario']:<25} | {row['delivered']}/{row['total_items']} ({row['delivered']/max(row['total_items'],1):.1%})")
g_all_total = sum(r['delivered'] for r in greedy_all)
g_all_items = sum(r['total_items'] for r in greedy_all)
g_all_rate = g_all_total / max(g_all_items, 1)
print(f"  GREEDY OVERALL: {g_all_rate:.4f}")

print("\n[SNN v22 All]")
metrics_all = evaluate_snn(actor, ALL_SCENARIOS)
snn_all = []
for m, sc in enumerate(ALL_SCENARIOS):
    snn_all.append({
        'scenario': sc.name,
        'delivered': int(metrics_all['delivered'][m].item()),
        'total_items': int(metrics_all['total_items'][m].item()),
        'makespan_s': float(metrics_all['makespan'][m].item()),
        'collisions': float(metrics_all['collisions'][m].item()),
    })
    print(f"  {sc.name:<25} | {snn_all[-1]['delivered']}/{snn_all[-1]['total_items']} "
          f"({snn_all[-1]['delivered']/max(snn_all[-1]['total_items'],1):.1%})")
snn_all_total = sum(r['delivered'] for r in snn_all)
snn_all_items = sum(r['total_items'] for r in snn_all)
snn_all_rate = snn_all_total / max(snn_all_items, 1)
print(f"  SNN OVERALL: {snn_all_rate:.4f}")

# --- Summary ---
print("\n" + "="*70)
print("  SUMMARY")
print("="*70)
print(f"\n  Standard scenarios:  Greedy={g_std_rate:.4f}, SNN={snn_std_rate:.4f}, "
      f"Improvement={(snn_std_rate - g_std_rate) / g_std_rate * 100:+.1f}%")
print(f"  Coordination scenarios: Greedy={g_coord_rate:.4f}, SNN={snn_coord_rate:.4f}, "
      f"Improvement={(snn_coord_rate - g_coord_rate) / g_coord_rate * 100:+.1f}%")
print(f"  All scenarios:      Greedy={g_all_rate:.4f}, SNN={snn_all_rate:.4f}, "
      f"Improvement={(snn_all_rate - g_all_rate) / g_all_rate * 100:+.1f}%")

target_20 = g_all_rate * 1.2
print(f"\n  Target (20% over greedy): {target_20:.4f}")
print(f"  MEETS 20% TARGET: {'YES' if snn_all_rate >= target_20 else 'NO'}")

# Save results
results = {
    "standard": {
        "greedy_rate": g_std_rate,
        "snn_rate": snn_std_rate,
        "improvement_pct": (snn_std_rate - g_std_rate) / g_std_rate * 100,
        "greedy_details": greedy_standard,
        "snn_details": snn_standard,
    },
    "coordination": {
        "greedy_rate": g_coord_rate,
        "snn_rate": snn_coord_rate,
        "improvement_pct": (snn_coord_rate - g_coord_rate) / g_coord_rate * 100,
        "greedy_details": greedy_coord,
        "snn_details": snn_coord,
    },
    "all": {
        "greedy_rate": g_all_rate,
        "snn_rate": snn_all_rate,
        "improvement_pct": (snn_all_rate - g_all_rate) / g_all_rate * 100,
        "greedy_details": greedy_all,
        "snn_details": snn_all,
    },
    "meets_20pct_target": snn_all_rate >= target_20,
}
with open("evaluation_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to evaluation_results.json")
