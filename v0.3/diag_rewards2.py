#!/usr/bin/env python3
"""Diagnostic: break down reward components for random policy."""
import sys, os, json
import numpy as np
import torch

sys.path.insert(0, "/home/andy/snn_project")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper

device = torch.device("cuda")
B_TRAIN = 32
N_ROB = 6

sc_list = []
for i in range(B_TRAIN):
    sc_list.append(ScenarioSpec(
        name=f"diag_{i}", seed=1000 + i * 7,
        num_batches=3, min_items=2, max_items=8,
    ))

base_env = GPUWarehouseEnvOptionB(
    batch_size=B_TRAIN, scenarios=sc_list, num_robots=N_ROB,
    max_time=120.0, device=str(device)
)
env = FixedOptionBEnvWrapper(
    base_env,
    dist_shaping_coef=0.6,
    pickup_bonus=2.0,
    delivery_bonus=10.0,
    omega_penalty_coef=0.002,
    enable_shaping=True,
)

obs, _ = env.reset()

# Run with random actions, tracking per-step reward stats
print("=== Running random actions, tracking per-step reward stats ===\n")

all_rewards = []
all_pickups = []
all_deliveries = []
all_geo = []
all_stall = []
all_spin = []
all_omega = []
all_potential = []

for step in range(100):
    v_rand = torch.rand(B_TRAIN, N_ROB, device=device) * 0.6
    w_rand = (torch.rand(B_TRAIN, N_ROB, device=device) * 2 - 1) * 2.0

    next_obs, _, rew, done, info = env.step(v_rand, w_rand)

    all_rewards.append(rew.sum().item())
    all_pickups.append(info.get("pickup_count", np.zeros(B_TRAIN)).sum().item())
    all_deliveries.append(info.get("delivery_count", np.zeros(B_TRAIN)).sum().item())
    all_geo.append(info.get("geodesic_dist", np.zeros(B_TRAIN)).mean().item())

    # Check info keys for reward breakdown
    if "stall_count" in info:
        all_stall.append(info["stall_count"].sum().item())
    else:
        all_stall.append(0)
    if "spin_count" in info:
        all_spin.append(info["spin_count"].sum().item())
    else:
        all_spin.append(0)
    all_omega.append((w_rand ** 2).mean().item())
    all_potential.append(info.get("potential_change", 0.0))

# Print summary
print(f"Steps analyzed: {len(all_rewards)}")
print(f"\n--- Reward Components (averaged over 100 steps, 32 batches) ---")
print(f"  Total reward:        mean={np.mean(all_rewards):.2f}, std={np.std(all_rewards):.2f}")
print(f"  Pickup count:        mean={np.mean(all_pickups):.4f} per step")
print(f"  Delivery count:      mean={np.mean(all_deliveries):.4f} per step")
print(f"  Stall count:         mean={np.mean(all_stall):.4f} per step")
print(f"  Spin count:          mean={np.mean(all_spin):.4f} per step")
print(f"  Omega² mean:         {np.mean(all_omega):.4f} (penalty coef=0.002)")
print(f"  Geodesic dist:       mean={np.mean(all_geo):.2f} m")

# Estimate potential-based shaping contribution
print(f"\n--- Potential-based shaping ---")
print(f"  Potential change info keys: {list(info.keys())}")

# Print info keys for one step
print(f"\n--- Info keys ---")
for k, v in info.items():
    if isinstance(v, np.ndarray):
        print(f"  {k}: shape={v.shape}, mean={v.mean():.4f}, min={v.min():.4f}, max={v.max():.4f}")
    elif isinstance(v, list):
        print(f"  {k}: list of {len(v)} items, sample={v[:3]}")
    else:
        print(f"  {k}: {v}")

# Check what base env metrics show
print(f"\n--- Base env metrics ---")
metrics = base_env.get_metrics()
for k, v in metrics.items():
    print(f"  {k}: {v}")
