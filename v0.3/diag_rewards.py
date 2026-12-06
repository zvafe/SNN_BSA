#!/usr/bin/env python3
"""Diagnostic: measure raw reward signal for random policy."""
import os, sys, json, math, time
import numpy as np
import torch
import sys, os, math

sys.path.insert(0, "/home/andy/snn_project")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper

device = torch.device("cuda")
B_TRAIN = 32
N_ROB = 6

# Create training scenarios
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

# Run with random actions for a few episodes, logging reward breakdown
print("=== Running 3 episodes with random actions ===\n")

for ep in range(3):
    local_obs, _ = env.reset()
    total_reward = 0.0
    total_pickup = 0.0
    total_delivery = 0.0
    total_stall = 0.0
    total_spin = 0.0
    total_living = 0.0
    total_geo = 0.0
    total_omega = 0.0
    total_potential = 0.0
    n_steps = 0

    for step in range(2400):  # 120s / 0.05s = 2400 steps max
        # Random actions
        v_rand = torch.rand(B_TRAIN, N_ROB, device=device) * 0.6
        w_rand = (torch.rand(B_TRAIN, N_ROB, device=device) * 2 - 1) * 2.0

        next_obs, _, rew, done, _ = env.step(v_rand, w_rand)

        # Get per-component rewards from base env
        # We'll just track the shaped reward
        total_reward += rew.sum().item()
        n_steps += 1

        if done.all().item():
            print(f"  Episode {ep+1}: done at step {step+1} ({(step+1)*0.05:.1f}s)")
            break

    avg_rew_per_step = total_reward / (B_TRAIN * N_ROB * max(n_steps, 1))
    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Avg reward/step/robot: {avg_rew_per_step:.4f}")
    print(f"  Steps: {n_steps}, Env done: {done.sum().item()}/{B_TRAIN}\n")

# Also run with zero actions (stationary policy)
print("=== Running with zero actions (stationary) ===\n")
local_obs, _ = env.reset()
total_reward = 0.0
n_steps = 0
for step in range(2400):
    v_zero = torch.zeros(B_TRAIN, N_ROB, device=device)
    w_zero = torch.zeros(B_TRAIN, N_ROB, device=device)
    _, _, rew, done, _ = env.step(v_zero, w_zero)
    total_reward += rew.sum().item()
    n_steps += 1
    if done.all().item():
        print(f"  Done at step {step+1}")
        break

avg_rew = total_reward / (B_TRAIN * N_ROB * max(n_steps, 1))
print(f"  Total reward: {total_reward:.2f}")
print(f"  Avg reward/step/robot: {avg_rew:.4f}")
print(f"  Steps: {n_steps}")

# Check v22 checkpoint exists
print("\n=== Checking v22 checkpoint ===")
idx = json.load(open("/home/andy/snn_project/weights/index.json"))
v22 = [e for e in idx if e.get("version") == 22]
if v22:
    print(f"  v22: {v22[0]['path']}")
    print(f"  unseen_deliv_rate: {v22[0].get('unseen_deliv_rate', 'N/A')}")
else:
    print("  v22 not found!")
