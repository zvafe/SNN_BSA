#!/usr/bin/env python3
"""Stable BC->RL training with curriculum learning and all 6 bug fixes."""
import os, sys, json, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/andy/snn_project")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.snn_mappo import CentralizedCritic, MAPPOConfig
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import save_option_b_checkpoint, load_checkpoint
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper, SymmetricPopSANActor

device = torch.device("cuda")
print(f"Device: {device}")

# ==============================================================================
# Greedy Baseline
# ==============================================================================
UNSEEN_SCENARIOS = [
    ScenarioSpec(name="unseen_small_static", seed=9001, num_batches=2, min_items=3, max_items=4),
    ScenarioSpec(name="unseen_small_inject", seed=9002, num_batches=2, min_items=2, max_items=3,
                 inject_time=12.0, inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")]),
    ScenarioSpec(name="unseen_large_5batch", seed=9003, num_batches=5, min_items=2, max_items=10),
]

print("\n=== Greedy Baseline ===")
greedy_results, _, _, _ = run_greedy_baselines(UNSEEN_SCENARIOS, num_robots=6, max_time=120.0)
for r in greedy_results:
    rate = r['delivered']/max(r['total_items'],1)
    print(f"  Greedy: {r['scenario']}: {r['delivered']}/{r['total_items']} ({rate:.1%})")
greedy_avg = np.mean([r['delivered']/max(r['total_items'],1) for r in greedy_results])
target = greedy_avg * 1.20
print(f"Greedy avg: {greedy_avg:.4f}, Target (20% over): {target:.4f}")

# ==============================================================================
# Evaluation function
# ==============================================================================
@torch.no_grad()
def evaluate(actor, scenarios, num_robots=6, max_time=120.0):
    base_env = GPUWarehouseEnvOptionB(batch_size=len(scenarios), scenarios=scenarios,
                                       num_robots=num_robots, max_time=max_time, device=str(device))
    env = FixedOptionBEnvWrapper(base_env, enable_shaping=False)
    local_obs, _ = env.reset()
    state = actor.init_state(len(scenarios) * num_robots, device=device)
    actor.eval()
    n_steps = int(round(max_time / env.dt))
    for step in range(n_steps):
        act_norm, _, state = actor.act_norm(local_obs.view(-1, 48), state, deterministic=True)
        v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
        local_obs, _, _, done, _ = env.step(v_cmd.view(len(scenarios), num_robots), w_cmd.view(len(scenarios), num_robots))
        if bool(done.all().item()):
            break
    metrics = env.get_metrics()
    deliv_rate = metrics["deliv_ratio"].mean().item()
    per_sc = []
    for m, sc in enumerate(scenarios):
        per_sc.append({"scenario": sc.name, "delivered": int(metrics["delivered"][m].item()),
                       "total_items": int(metrics["total_items"][m].item()),
                       "deliv_rate": float(metrics["deliv_ratio"][m].item())})
    return {"deliv_rate": deliv_rate, "per_scenario": per_sc}

# ==============================================================================
# Curriculum: start with 3 robots, then 6
# ==============================================================================
print("\n=== Stable MAPPO Training ===")

# Config
B_TRAIN = 8
rollout_T = 600  # 30s per rollout

# Create actor
actor = SymmetricPopSANActor(obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8, substeps=4,
                              use_bf16=False, env_max_v=0.6, env_max_w=2.0).to(device)
actor.init_rl_log_std()

# Create critic
critic = CentralizedCritic(state_dim=64, hidden_dim=256, num_robots=6).to(device)

# Optimizers with low LR for stability
actor_opt = torch.optim.Adam(actor.parameters(), lr=5e-5)
critic_opt = torch.optim.Adam(critic.parameters(), lr=1e-4)

# Curriculum stages: (name, num_robots, max_updates, rollout_T, advance_gate)
curriculum = [
    ("curriculum_3robots", 3, 100, 600, 0.50),
    ("curriculum_4robots", 4, 80, 600, 0.50),
    ("curriculum_6robots", 6, 150, 600, 0.70),
]

history = {"update": [], "stage": [], "val_deliv_rate": [], "val_score": []}
best_val_rate = 0.0

for stage_idx, (stage_name, n_rob, max_upds, r_T, advance_gate) in enumerate(curriculum):
    print(f"\n{'='*60}")
    print(f"Stage: {stage_name} (robots={n_rob}, max_updates={max_upds}, B={B_TRAIN}, T={r_T})")
    print(f"{'='*60}")

    # Create training scenarios
    sc_list = [ScenarioSpec(name=f'train_{stage_name}_{i}', seed=3000+stage_idx*1000+i*7,
                             num_batches=2, min_items=2, max_items=6) for i in range(B_TRAIN)]
    base_env = GPUWarehouseEnvOptionB(batch_size=B_TRAIN, scenarios=sc_list, num_robots=n_rob,
                                       max_time=120.0, device=str(device))
    env = FixedOptionBEnvWrapper(base_env, dist_shaping_coef=0.6, pickup_bonus=2.0,
                                  delivery_bonus=10.0, omega_penalty_coef=0.002, enable_shaping=True)

    stage_best = 0.0
    no_improve = 0

    for u in range(max_upds):
        # Reset environments and actor state
        local_obs, global_state = env.reset()
        actor_state = actor.init_state(B_TRAIN * n_rob, device=device)
        robot_ids = (torch.arange(B_TRAIN * n_rob, device=device) % n_rob).long()

        # Collect rollout
        obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], [], []
        actor.eval()
        critic.eval()

        with torch.no_grad():
            for t in range(r_T):
                obs_flat = local_obs.view(-1, 48)
                st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN*n_rob, 64)
                act_norm, lp, actor_state = actor.act_norm(obs_flat, actor_state, deterministic=False)
                val = critic(st_flat, robot_ids).squeeze(-1)
                v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
                next_obs, next_gs, rew, done, _ = env.step(v_cmd.view(B_TRAIN, n_rob), w_cmd.view(B_TRAIN, n_rob))
                done_flat = done.unsqueeze(1).expand(B_TRAIN, n_rob).reshape(B_TRAIN*n_rob)
                actor_state = actor.reset_state_on_done(actor_state, done_flat)
                obs_buf.append(obs_flat)
                st_buf.append(st_flat)
                act_buf.append(act_norm)
                lp_buf.append(lp)
                rew_buf.append(rew.view(B_TRAIN*n_rob))
                done_buf.append(done_flat)
                val_buf.append(val)
                local_obs, global_state = next_obs, next_gs
                if bool(done.all().item()):
                    break

        T_actual = len(rew_buf)
        B_R = B_TRAIN * n_rob
        if T_actual == 0:
            continue

        rewards = torch.stack(rew_buf, dim=0)
        dones = torch.stack(done_buf, dim=0)
        values = torch.stack(val_buf, dim=0)

        # GAE
        gae = torch.zeros(B_R, device=device)
        advantages = torch.zeros(T_actual, B_R, device=device)
        returns = torch.zeros(T_actual, B_R, device=device)
        next_v = critic(st_buf[-1], robot_ids).squeeze(-1)

        for t in reversed(range(T_actual)):
            v_next = next_v if t == T_actual - 1 else values[t + 1]
            not_done = 1.0 - dones[t].float()
            delta = rewards[t] + 0.99 * not_done * v_next - values[t]
            gae = delta + 0.99 * 0.95 * not_done * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        # PPO update with gradient clipping
        actor.train()
        critic.train()
        snn_state = actor.init_state(B_R, device=device)

        for ep in range(1):  # Only 1 PPO epoch for stability
            for t0 in range(0, T_actual, 24):
                t1 = min(T_actual, t0 + 24)
                # Detach state at chunk boundaries to break computation graph
                snn_state = tuple(s.detach() for s in snn_state)
                actor_opt.zero_grad(set_to_none=True)
                critic_opt.zero_grad(set_to_none=True)

                pi_loss_c, v_loss_c, ent_c = 0.0, 0.0, 0.0
                for k in range(t0, t1):
                    # Forward pass to get mean and next state
                    mean_norm, next_snn = actor.forward_norm(obs_buf[k], snn_state)
                    std = actor.log_std.float().clamp(-4.0, 1.0).exp().expand_as(mean_norm)
                    dist = torch.distributions.Normal(mean_norm, std)
                    lp = dist.log_prob(act_buf[k].float()).sum(dim=-1)
                    ent = dist.entropy().sum(dim=-1)

                    # Detach next_state to prevent graph accumulation
                    next_snn = tuple(s.detach() for s in next_snn)
                    snn_state = actor.reset_state_on_done(next_snn, dones[k].bool())
                    snn_state = tuple(s.detach() for s in snn_state)

                    ratio = torch.exp((lp - lp_buf[k]).clamp(-10.0, 10.0))
                    surr1 = ratio * advantages[k]
                    surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages[k]
                    pi_loss_c += -torch.min(surr1, surr2).mean()
                    v_pred = critic(st_buf[k], (torch.arange(B_R, device=device) % n_rob).long()).squeeze(-1)
                    v_loss_c += F.mse_loss(v_pred, returns[k])
                    ent_c += ent.mean()

                chunk_n = float(t1 - t0)
                loss = (pi_loss_c/chunk_n) + 0.5 * (v_loss_c/chunk_n) - 0.005 * (ent_c/chunk_n)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                actor_opt.step()
                critic_opt.step()

        # Evaluate every 5 updates
        if (u + 1) % 5 == 0 or u == max_upds - 1:
            val_res = evaluate(actor, UNSEEN_SCENARIOS, num_robots=6, max_time=120.0)
            val_rate = val_res["deliv_rate"]
            history["update"].append(u + 1)
            history["stage"].append(stage_name)
            history["val_deliv_rate"].append(val_rate)
            history["val_score"].append(val_rate - 0.03 * np.mean([max(0, 1-ps["deliv_rate"]) for ps in val_res["per_scenario"]]))

            print(f"  Update {u+1}: deliv_rate={val_rate:.4f} (best={stage_best:.4f})")
            for ps in val_res["per_scenario"]:
                print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

            if val_rate > stage_best:
                stage_best = val_rate
                # Save checkpoint
                ckpt = save_option_b_checkpoint(actor, critic, None, stage_name,
                                                 val_rate, val_rate, 0,
                                                 weights_dir="/home/andy/snn_project/weights")
                print(f"    [SAVE] v{ckpt['version']}: deliv={val_rate:.4f}")

            if val_rate >= advance_gate and u < max_upds - 1:
                print(f"    [GATE PASSED] {val_rate:.4f} >= {advance_gate:.2f}")
                break

            if val_rate >= stage_best - 0.01:
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 3:
                print(f"    [EARLY STOP] best={stage_best:.4f}")
                break

    if stage_best > best_val_rate:
        best_val_rate = stage_best

print(f"\n=== Final Best: {best_val_rate:.4f} vs target {target:.4f} ===")
print(f"MEETS 20% TARGET: {best_val_rate >= target}")

# Save history
with open("/home/andy/snn_project/training_history_stable.json", "w") as f:
    json.dump(history, f, indent=2)
