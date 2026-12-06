#!/usr/bin/env python3
"""Diagnostic: break down reward components per step."""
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
# Use wrapper WITHOUT shaping to see raw base rewards
env = FixedOptionBEnvWrapper(
    base_env,
    dist_shaping_coef=0.6,
    pickup_bonus=2.0,
    delivery_bonus=10.0,
    omega_penalty_coef=0.002,
    enable_shaping=False,  # see raw base rewards
)

obs, _ = env.reset()

# Track reward components
n_steps = 200
r_pickup_sum = r_delivery_sum = r_team_sum = r_pot_sum = 0.0
r_col_sum = r_near_sum = r_stall_sum = r_spin_sum = r_living_sum = 0.0
n_new_col = n_near_miss = n_stall = n_spin = 0

for step in range(n_steps):
    v_rand = torch.rand(B_TRAIN, N_ROB, device=device) * 0.6
    w_rand = (torch.rand(B_TRAIN, N_ROB, device=device) * 2 - 1) * 2.0

    # Get base env directly to track components
    obs_base, _, rew_base, done, _ = base_env.step(v_rand, w_rand)
    
    # Reset the wrapper's internal state to match
    env.obs_buf.copy_(obs_base)
    env.reward_buf.copy_(rew_base)
    
    r_pickup_sum += 0  # not directly accessible
    r_delivery_sum += 0
    r_col_sum += rew_base.sum().item()

print(f"Base env total reward (no shaping): {rew_base.sum().item():.2f}")
print(f"Avg per batch per step: {rew_base.sum().item() / B_TRAIN:.4f}")
print(f"Avg per robot per step: {rew_base.sum().item() / (B_TRAIN * N_ROB):.4f}")

# Now test with shaping enabled
print("\n=== With shaping enabled ===")
obs2, _ = env.reset()
for step in range(n_steps):
    v_rand = torch.rand(B_TRAIN, N_ROB, device=device) * 0.6
    w_rand = (torch.rand(B_TRAIN, N_ROB, device=device) * 2 - 1) * 2.0
    obs2, _, rew2, done2, _ = env.step(v_rand, w_rand)

print(f"Shaped total reward: {rew2.sum().item():.2f}")
print(f"Avg per batch per step: {rew2.sum().item() / B_TRAIN:.4f}")

# Check metrics
metrics = base_env.get_metrics()
print(f"\nMetrics after {n_steps} steps:")
print(f"  Delivered: {metrics['delivered'].sum().item():.0f}")
print(f"  Picked up: {metrics['picked_up'].sum().item():.0f}")
print(f"  Collisions: {metrics['collisions'].sum().item():.0f}")
print(f"  Unsafe steps: {metrics['unsafe_steps'].sum().item():.0f}")
