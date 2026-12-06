#!/usr/bin/env python3
"""Verify warmup collision penalty scaling works."""
import sys, os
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

# Test 1: With collision_penalty_scale=0.0 and warmup
print("=== Test 1: collision_penalty_scale=0.0 (warmup) ===")
env = FixedOptionBEnvWrapper(
    base_env,
    dist_shaping_coef=0.6,
    pickup_bonus=2.0,
    delivery_bonus=10.0,
    omega_penalty_coef=0.002,
    enable_shaping=True,
    collision_penalty_scale=0.0,
)
obs, _ = env.reset()

rew_sum = 0.0
n_steps = 105
for t in range(n_steps):
    env.begin_rollout()  # reset per-rollout counter
    for step in range(n_steps):
        v_rand = torch.rand(B_TRAIN, N_ROB, device=device) * 0.6
        w_rand = (torch.rand(B_TRAIN, N_ROB, device=device) * 2 - 1) * 2.0
        _, _, rew, done, _ = env.step(v_rand, w_rand)
        rew_sum += rew.sum().item()
    break  # just one rollout

avg_rew = rew_sum / (B_TRAIN * N_ROB * n_steps)
print(f"  Avg reward/robot/step: {avg_rew:.4f}")
print(f"  Total reward: {rew_sum:.2f}")

# Test 2: Without warmup (collision_penalty_scale=1.0)
print("\n=== Test 2: collision_penalty_scale=1.0 (no warmup) ===")
base_env2 = GPUWarehouseEnvOptionB(
    batch_size=B_TRAIN, scenarios=sc_list, num_robots=N_ROB,
    max_time=120.0, device=str(device)
)
env2 = FixedOptionBEnvWrapper(
    base_env2,
    dist_shaping_coef=0.6,
    pickup_bonus=2.0,
    delivery_bonus=10.0,
    omega_penalty_coef=0.002,
    enable_shaping=True,
    collision_penalty_scale=1.0,
)
obs2, _ = env2.reset()

rew_sum2 = 0.0
for t in range(n_steps):
    v_rand = torch.rand(B_TRAIN, N_ROB, device=device) * 0.6
    w_rand = (torch.rand(B_TRAIN, N_ROB, device=device) * 2 - 1) * 2.0
    _, _, rew, done, _ = env2.step(v_rand, w_rand)
    rew_sum2 += rew.sum().item()

avg_rew2 = rew_sum2 / (B_TRAIN * N_ROB * n_steps)
print(f"  Avg reward/robot/step: {avg_rew2:.4f}")
print(f"  Total reward: {rew_sum2:.2f}")

print(f"\n=== Improvement from warmup ===")
print(f"  Without warmup: {avg_rew2:.4f}")
print(f"  With warmup:    {avg_rew:.4f}")
print(f"  Ratio: {avg_rew / max(abs(avg_rew2), 0.001):.2f}x")
