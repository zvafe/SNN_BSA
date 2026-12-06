#!/usr/bin/env python3
"""Curriculum training: 4 robots → 5 robots → 6 robots.

This script trains the SNN MAPPO policy with a curriculum that gradually
increases the number of robots, starting from 4 (where performance was best)
and progressing to 6 (target configuration).

Key design decisions:
- Start with 4 robots, 200 updates (long training to learn coordination)
- Transition to 5 robots, 100 updates  
- Transition to 6 robots, 200 updates (final target)
- Use original reward parameters that worked during initial training
- Conservative learning rate (1e-4) to prevent policy collapse
- 1 PPO epoch per update (more stable than 3)
- Evaluation every 10 updates
"""
import os
import sys
import math
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

sys.path.insert(0, "/home/andy/snn_project")

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

from sim.gpu_env import ScenarioSpec
from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.snn_mappo import CentralizedCritic, MAPPOConfig
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import save_option_b_checkpoint, load_index, load_checkpoint
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper, SymmetricPopSANActor

# Disable torch.compile to avoid issues
import sim.gpu_env_option_b as geo
_orig_init = geo.GPUWarehouseEnvOptionB.__init__
def _patched_init(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    self._compiled_step = self._step_impl
geo.GPUWarehouseEnvOptionB.__init__ = _patched_init

# ==============================================================================
# Configuration
# ==============================================================================

UNSEEN_VAL_SCENARIOS = [
    ScenarioSpec(name="unseen_small_static", seed=9001, num_batches=2, min_items=3, max_items=4),
    ScenarioSpec(
        name="unseen_small_inject",
        seed=9002,
        num_batches=2,
        min_items=2,
        max_items=3,
        inject_time=12.0,
        inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")],
    ),
    ScenarioSpec(name="unseen_large_5batch", seed=9003, num_batches=5, min_items=2, max_items=10),
]

# Curriculum: (stage_name, num_robots, max_updates, rollout_T, advance_gate)
# Start with 4 robots (where SNN performed best), gradually add more
CURRICULUM = [
    ("stage_4robots", 4, 100, 1200, 0.60),   # 4 robots: learn basic coordination
    ("stage_5robots", 5, 50, 1200, 0.60),    # 5 robots: transition
    ("stage_6robots", 6, 100, 1200, 0.60),   # 6 robots: final target
]

B_TRAIN = 32  # batch size
ROLLOUT_T = 1200  # 60 seconds per rollout

# Conservative MAPPO config
MAPPO_ACTOR_LR = 1e-4      # Lower than original 2.5e-4
MAPPO_CRITIC_LR = 3e-4     # Lower than original 8e-4
MAPPO_VF_COEF = 0.5
MAPPO_ENT_COEF = 0.005
MAPPO_MAX_GRAD_NORM = 0.5
BC_CHUNK_LEN = 24
MIN_DELIV_GATE = 0.60

greedy_avg_deliv = 0.7778
TARGET = greedy_avg_deliv * 1.20  # 0.9333

# ==============================================================================
# Evaluation
# ==============================================================================

@torch.no_grad()
def evaluate_option_b(actor, scenarios, num_robots=6, max_time=120.0):
    base_env = GPUWarehouseEnvOptionB(
        batch_size=len(scenarios),
        scenarios=scenarios,
        num_robots=num_robots,
        max_time=max_time,
        device=str(device),
    )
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
    deliv_rate = metrics["deliv_ratio"].mean().item()
    total_deliv = float(metrics["delivered"].sum().item())
    total_items = float(metrics["total_items"].sum().item())
    mean_col = float(metrics["collisions"].mean().item())
    mean_mk = float(metrics["makespan"].mean().item())
    val_score = deliv_rate - 0.03 * mean_col - 0.001 * mean_mk
    per_sc = []
    for m, sc in enumerate(scenarios):
        per_sc.append({
            "scenario": sc.name,
            "delivered": int(metrics["delivered"][m].item()),
            "total_items": int(metrics["total_items"][m].item()),
            "deliv_rate": float(metrics["deliv_ratio"][m].item()),
            "makespan_s": float(metrics["makespan"][m].item()),
            "collisions": float(metrics["collisions"][m].item()),
        })
    return {
        "val_score": val_score,
        "deliv_rate": deliv_rate,
        "total_deliv": total_deliv,
        "total_items": total_items,
        "mean_collisions": mean_col,
        "mean_makespan": mean_mk,
        "per_scenario": per_sc,
    }


def make_stage_scenarios(stage_name, base_seed, num_envs):
    sc_list = []
    for i in range(num_envs):
        s = base_seed + i
        if stage_name == "stage_4robots":
            # 4-robot training: mix of easy and medium scenarios
            if i % 3 == 0:
                sc_list.append(ScenarioSpec(name=f"4_{i}", seed=s, num_batches=2, min_items=3, max_items=4))
            elif i % 3 == 1:
                sc_list.append(ScenarioSpec(name=f"4_{i}", seed=s, num_batches=3, min_items=2, max_items=6))
            else:
                sc_list.append(ScenarioSpec(name=f"4_{i}", seed=s, num_batches=5, min_items=3, max_items=10))
        elif stage_name == "stage_5robots":
            sc_list.append(ScenarioSpec(name=f"5_{i}", seed=s, num_batches=4, min_items=2, max_items=8))
        else:  # stage_6robots
            inj = [("virginia", "primary_line_1"), ("burley", "primary_line_2")] if (i % 4 == 1) else None
            shuf = 14.0 if (i % 4 == 2) else None
            sc_list.append(ScenarioSpec(
                name=f"6_{i}", seed=s, num_batches=5, min_items=2, max_items=12,
                inject_time=15.0 if inj else None, inject_items=inj, shuffle_time=shuf,
            ))
    return sc_list


# ==============================================================================
# Main Training Loop
# ==============================================================================

print("\n" + "=" * 70)
print("CURRICULUM TRAINING: 4 → 5 → 6 ROBOT SNN MAPPO")
print("=" * 70)
print(f"Target: {TARGET:.4f} (20% over greedy {greedy_avg_deliv:.4f})")
print(f"Curriculum: {len(CURRICULUM)} stages")
for name, n_rob, max_upds, _, _ in CURRICULUM:
    print(f"  {name}: {n_rob} robots, {max_upds} updates")

# Initialize SNN with larger architecture for better capacity
actor = SymmetricPopSANActor(
    obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8, substeps=4,
    use_bf16=True,
    env_max_v=0.55, env_max_w=2.80,
).to(device)

# Try to load best checkpoint as starting point
idx = load_index("weights")
stage_entries = [e for e in idx if "stage" in str(e.get("stage", ""))]
if stage_entries:
    best = max(stage_entries, key=lambda e: float(e.get("fitness", -1e9)))
    print(f"\nLoading checkpoint v{best['version']} as initialization")
    ckpt = load_checkpoint(best["path"], device=str(device))
    actor.load_state_dict(ckpt["actor_state_dict"])
else:
    print("\nNo checkpoint found, starting from random initialization")

critic = CentralizedCritic(state_dim=64, hidden_dim=256).to(device)

# Conservative optimizer
actor_opt = torch.optim.Adam(actor.parameters(), lr=MAPPO_ACTOR_LR)
critic_opt = torch.optim.Adam(critic.parameters(), lr=MAPPO_CRITIC_LR)

history = {
    "update": [],
    "stage": [],
    "mean_reward": [],
    "policy_loss": [],
    "value_loss": [],
    "entropy": [],
    "val_updates": [],
    "val_deliv_rate": [],
    "val_collisions": [],
    "val_score": [],
    "greedy_avg_deliv": float(greedy_avg_deliv),
    "target": TARGET,
}

best_val_score = -1e9
global_upd = 0

for stage_idx, (stage_name, n_rob, max_upds, rollout_T, advance_gate) in enumerate(CURRICULUM):
    print(f"\n{'='*70}")
    print(f"STAGE: {stage_name} (robots={n_rob}, max_updates={max_upds})")
    print(f"{'='*70}")

    sc_list = make_stage_scenarios(stage_name, base_seed=1000 + stage_idx * 1000, num_envs=B_TRAIN)
    base_env = GPUWarehouseEnvOptionB(
        batch_size=B_TRAIN, scenarios=sc_list, num_robots=n_rob, max_time=120.0, device=str(device)
    )
    # Use original reward parameters (proven to work)
    env = FixedOptionBEnvWrapper(
        base_env,
        dist_shaping_coef=0.6,
        pickup_bonus=2.0,
        delivery_bonus=10.0,
        omega_penalty_coef=0.002,
        enable_shaping=True,
        collision_penalty_scale=1.0,
    )
    local_obs, global_state = env.reset()
    actor_state = actor.init_state(B_TRAIN * n_rob, device=device)

    stage_best_deliv = 0.0
    no_improve_count = 0

    # Evaluate before training this stage
    if n_rob == 6:
        val_res = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
        print(f"[Before stage] Unseen: {val_res['deliv_rate']:.4f}")
        for ps in val_res["per_scenario"]:
            print(f"  {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

    for u in range(max_upds):
        global_upd += 1
        obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], [], []
        actor.eval()
        critic.eval()

        with torch.no_grad():
            for t in range(rollout_T):
                obs_flat = local_obs.view(-1, 48)
                st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN * n_rob, 64)
                act_norm, lp, next_state = actor.act_norm(obs_flat, actor_state, deterministic=False)
                val = critic(st_flat).squeeze(-1)
                v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
                next_obs, next_gs, rew, done, _ = env.step(
                    v_cmd.view(B_TRAIN, n_rob),
                    w_cmd.view(B_TRAIN, n_rob),
                )
                done_flat = done.unsqueeze(1).expand(B_TRAIN, n_rob).reshape(B_TRAIN * n_rob)
                actor_state = actor.reset_state_on_done(next_state, done_flat)
                obs_buf.append(obs_flat)
                st_buf.append(st_flat)
                act_buf.append(act_norm)
                lp_buf.append(lp)
                rew_buf.append(rew.view(B_TRAIN * n_rob))
                done_buf.append(done_flat)
                val_buf.append(val)
                if bool(done.all().item()):
                    local_obs, global_state = env.reset()
                    actor_state = actor.init_state(B_TRAIN * n_rob, device=device)

            next_st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN * n_rob, 64)
            next_val = critic(next_st_flat).squeeze(-1)

        # GAE
        rewards = torch.stack(rew_buf, dim=0)
        dones = torch.stack(done_buf, dim=0).float()
        values = torch.stack(val_buf, dim=0)
        T_actual = len(rew_buf)
        B_R = B_TRAIN * n_rob

        advantages = torch.zeros(T_actual, B_R, device=device)
        returns = torch.zeros(T_actual, B_R, device=device)
        gae = torch.zeros(B_R, device=device)

        for t in reversed(range(T_actual)):
            v_next = next_val if t == T_actual - 1 else values[t + 1]
            not_done = 1.0 - dones[t]
            delta = rewards[t] + 0.99 * not_done * v_next - values[t]
            gae = delta + 0.99 * 0.95 * not_done * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO update with 1 epoch (more stable)
        actor.train()
        critic.train()
        for _ in range(1):  # 1 PPO epoch
            snn_state = actor.init_state(B_R, device=device)
            for t0 in range(0, T_actual, BC_CHUNK_LEN):
                t1 = min(T_actual, t0 + BC_CHUNK_LEN)
                if isinstance(snn_state, tuple):
                    snn_state = tuple(s.detach() for s in snn_state)
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)
                pi_loss_c = 0.0
                v_loss_c = 0.0
                for k in range(t0, t1):
                    lp, ent, next_snn = actor.evaluate_norm(obs_buf[k], snn_state, act_buf[k])
                    snn_state = actor.reset_state_on_done(next_snn, dones[k].bool())
                    ratio = torch.exp((lp - lp_buf[k]).clamp(-10.0, 10.0))
                    surr1 = ratio * advantages[k]
                    surr2 = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages[k]
                    pi_loss_k = -torch.min(surr1, surr2).mean() - 0.005 * ent.mean()
                    v_pred = critic(st_buf[k]).squeeze(-1)
                    v_loss_k = F.mse_loss(v_pred, returns[k])
                    pi_loss_c += pi_loss_k
                    v_loss_c += v_loss_k
                chunk_n = float(t1 - t0)
                loss = (pi_loss_c / chunk_n) + 0.5 * (v_loss_c / chunk_n)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                actor_opt.step()
                critic_opt.step()

        mean_rew = float(rewards.sum(dim=0).mean().item())

        history["update"].append(global_upd)
        history["stage"].append(stage_name)
        history["mean_reward"].append(mean_rew)
        history["policy_loss"].append(float(pi_loss_c.item() / chunk_n))
        history["value_loss"].append(float(v_loss_c.item() / chunk_n))
        history["entropy"].append(float(ent.mean().item()))

        # Evaluate periodically (every 20 updates)
        if (u + 1) % 20 == 0 or u == max_upds - 1:
            val_res = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=n_rob, max_time=120.0)
            print(f"\n  [Update {global_upd}/{max_upds}] Stage {stage_name} ({n_rob} robots) | "
                  f"rew={mean_rew:.2f} | "
                  f"Unseen: {val_res['deliv_rate']:.4f} "
                  f"(target {TARGET:.4f}, gap {TARGET - val_res['deliv_rate']:.4f})")
            for ps in val_res["per_scenario"]:
                print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

            if n_rob == 6:
                val_res = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
                history["val_updates"].append(global_upd)
                history["val_deliv_rate"].append(val_res["deliv_rate"])
                history["val_collisions"].append(val_res["mean_collisions"])
                history["val_score"].append(val_res["val_score"])
                print(f"\n  [Update {global_upd}] Stage {stage_name} | "
                      f"rew={mean_rew:.2f} | "
                      f"Unseen: {val_res['deliv_rate']:.4f} "
                      f"(target {TARGET:.4f}, gap {TARGET - val_res['deliv_rate']:.4f})")
                for ps in val_res["per_scenario"]:
                    print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

                if val_res["deliv_rate"] > stage_best_deliv:
                    stage_best_deliv = val_res["deliv_rate"]
                    ckpt_path = save_option_b_checkpoint(
                        actor, critic, None, stage_name,
                        val_res["val_score"], val_res["deliv_rate"],
                        int(val_res["mean_collisions"] * len(UNSEEN_VAL_SCENARIOS)),
                        weights_dir="/home/andy/snn_project/weights"
                    )
                    print(f"    [SAVE] v{ckpt_path['version']}: deliv={val_res['deliv_rate']:.4f}")

                if val_res["deliv_rate"] >= advance_gate and u < max_upds - 1:
                    print(f"    [GATE] deliv_rate={val_res['deliv_rate']:.4f} >= {advance_gate:.2f}")
                    break

                if val_res["deliv_rate"] >= stage_best_deliv:
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                if no_improve_count >= 5:
                    print(f"    [EARLY STOP] No improvement for 50 evals, best={stage_best_deliv:.4f}")
                    break

    print(f"\nStage {stage_name} complete. Best deliv_rate: {stage_best_deliv:.4f}")

# ==============================================================================
# Final Evaluation
# ==============================================================================
print("\n" + "=" * 70)
print("FINAL EVALUATION")
print("=" * 70)

# Evaluate with 6 robots
val_res = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
print(f"\n[SNN Unseen] Overall: {val_res['deliv_rate']:.4f} delivery rate")
for ps in val_res["per_scenario"]:
    print(f"  {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

print(f"\n=== SNN vs Greedy Comparison ===")
print(f"Greedy avg delivery rate: {greedy_avg_deliv:.4f}")
print(f"Target (20% over greedy): {TARGET:.4f}")
print(f"SNN delivery rate: {val_res['deliv_rate']:.4f}")
improvement = (val_res['deliv_rate'] - greedy_avg_deliv) / greedy_avg_deliv
print(f"Improvement: {improvement:.1%}")
print(f"MEETS 20% TARGET: {val_res['deliv_rate'] >= TARGET}")

# Save training history
with open("/home/andy/snn_project/training_history_v5.json", "w") as f:
    json.dump(history, f, indent=2)
print(f"\nSaved training history to training_history_v5.json")
