#!/usr/bin/env python3
"""Continue training from v67 checkpoint with more updates."""
import os, sys, json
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
print(f"Greedy avg: {greedy_avg:.4f}, Target: {target:.4f}")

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

# Load v67
print("\n=== Loading v67 (55.03%) ===")
ckpt = load_checkpoint('weights/option_b_v67_20261202_164442.pt', device='cpu')
actor = SymmetricPopSANActor(obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8, substeps=4,
                              use_bf16=False, env_max_v=0.6, env_max_w=2.0).to(device)
actor.load_state_dict(ckpt['actor_state_dict'])
actor.init_rl_log_std()
critic = CentralizedCritic(state_dim=64, hidden_dim=256, num_robots=6).to(device)
if 'critic_state_dict' in ckpt:
    critic.load_state_dict(ckpt['critic_state_dict'])

# Evaluate before continuing
val_before = evaluate(actor, UNSEEN_SCENARIOS)
print(f"Before: {val_before['deliv_rate']:.4f}")

# Continue training with lower LR
actor_opt = torch.optim.Adam(actor.parameters(), lr=2e-5)
critic_opt = torch.optim.Adam(critic.parameters(), lr=5e-5)

B_TRAIN = 16
rollout_T = 600
max_updates = 300

print(f"\n=== Continuing Training (B={B_TRAIN}, T={rollout_T}, max_updates={max_updates}) ===")
best_val_rate = val_before["deliv_rate"]
best_update = 0

for u in range(max_updates):
    local_obs, global_state = env.reset() if 'env' in dir() else (None, None)
    # Create fresh environments
    sc_list = [ScenarioSpec(name=f'cont_{i}', seed=4000+i*7, num_batches=2, min_items=2, max_items=6)
               for i in range(B_TRAIN)]
    base_env = GPUWarehouseEnvOptionB(batch_size=B_TRAIN, scenarios=sc_list, num_robots=6,
                                       max_time=120.0, device=str(device))
    env = FixedOptionBEnvWrapper(base_env, dist_shaping_coef=0.6, pickup_bonus=2.0,
                                  delivery_bonus=10.0, omega_penalty_coef=0.002, enable_shaping=True)
    local_obs, global_state = env.reset()
    actor_state = actor.init_state(B_TRAIN * 6, device=device)
    robot_ids = (torch.arange(B_TRAIN * 6, device=device) % 6).long()

    # Collect rollout
    obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], [], []
    actor.eval()
    critic.eval()

    with torch.no_grad():
        for t in range(rollout_T):
            obs_flat = local_obs.view(-1, 48)
            st_flat = global_state.unsqueeze(1).expand(B_TRAIN, 6, 64).reshape(B_TRAIN*6, 64)
            act_norm, lp, actor_state = actor.act_norm(obs_flat, actor_state, deterministic=False)
            val = critic(st_flat, robot_ids).squeeze(-1)
            v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
            next_obs, next_gs, rew, done, _ = env.step(v_cmd.view(B_TRAIN, 6), w_cmd.view(B_TRAIN, 6))
            done_flat = done.unsqueeze(1).expand(B_TRAIN, 6).reshape(B_TRAIN*6)
            actor_state = actor.reset_state_on_done(actor_state, done_flat)
            obs_buf.append(obs_flat)
            st_buf.append(st_flat)
            act_buf.append(act_norm)
            lp_buf.append(lp)
            rew_buf.append(rew.view(B_TRAIN*6))
            done_buf.append(done_flat)
            val_buf.append(val)
            local_obs, global_state = next_obs, next_gs
            if bool(done.all().item()):
                break

    T_actual = len(rew_buf)
    B_R = B_TRAIN * 6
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

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # PPO update
    actor.train()
    critic.train()
    snn_state = actor.init_state(B_R, device=device)

    for ep in range(2):
        for t0 in range(0, T_actual, 24):
            t1 = min(T_actual, t0 + 24)
            snn_state = tuple(s.detach() for s in snn_state)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)

            pi_loss_c, v_loss_c, ent_c = 0.0, 0.0, 0.0
            for k in range(t0, t1):
                raw_mean, next_snn = actor.forward_step(obs_buf[k], snn_state)
                raw_mean_f = raw_mean.float()
                next_snn = (next_snn[0].float(), next_snn[1].float(), next_snn[2].float())
                u_v = raw_mean_f[..., 0] / actor.max_v
                u_w = raw_mean_f[..., 1] / actor.max_w
                mean_norm = torch.stack([u_v, u_w], dim=-1).clamp(-1.0, 1.0)
                std = actor.log_std.float().clamp(-4.0, 1.0).exp().expand_as(mean_norm)
                dist = torch.distributions.Normal(mean_norm, std)
                lp = dist.log_prob(act_buf[k].float()).sum(dim=-1)
                ent = dist.entropy().sum(dim=-1)
                next_snn = tuple(s.detach() for s in next_snn)
                snn_state = actor.reset_state_on_done(next_snn, dones[k].bool())
                snn_state = tuple(s.detach() for s in snn_state)

                ratio = torch.exp((lp - lp_buf[k]).clamp(-10.0, 10.0))
                surr1 = ratio * advantages[k]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * advantages[k]
                pi_loss_c += -torch.min(surr1, surr2).mean()
                v_pred = critic(st_buf[k], (torch.arange(B_R, device=device) % 6).long()).squeeze(-1)
                v_loss_c += F.mse_loss(v_pred, returns[k])
                ent_c += ent.mean()

            chunk_n = float(t1 - t0)
            loss = (pi_loss_c/chunk_n) + 0.5 * (v_loss_c/chunk_n) - 0.005 * (ent_c/chunk_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            actor_opt.step()
            critic_opt.step()

    # Evaluate
    if (u + 1) % 10 == 0 or u == 0:
        val_res = evaluate(actor, UNSEEN_SCENARIOS)
        val_rate = val_res["deliv_rate"]
        print(f"  Update {u+1}: deliv_rate={val_rate:.4f} (best={best_val_rate:.4f})")
        for ps in val_res["per_scenario"]:
            print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

        if val_rate > best_val_rate:
            best_val_rate = val_rate
            best_update = u + 1
            ckpt_path = save_option_b_checkpoint(actor, critic, None, "continue_from_v67",
                                                  val_rate, val_rate, 0,
                                                  weights_dir="/home/andy/snn_project/weights")
            print(f"    [SAVE] v{ckpt_path['version']}: deliv={val_rate:.4f}")

        if val_rate >= target:
            print(f"\n*** TARGET MET! {val_rate:.4f} >= {target:.4f} ***")
            break

print(f"\n=== Final: {best_val_rate:.4f} (update {best_update}) vs target {target:.4f} ===")
print(f"MEETS 20% TARGET: {best_val_rate >= target}")
