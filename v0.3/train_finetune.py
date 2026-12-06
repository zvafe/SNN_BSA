#!/usr/bin/env python3
"""Fine-tune existing best checkpoint with all 6 bug fixes applied."""
import os, sys, json, time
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
from sim.weights_manager import save_option_b_checkpoint, load_index, load_checkpoint
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper, SymmetricPopSANActor

device = torch.device("cuda")
print(f"Device: {device} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# ==============================================================================
# Greedy Baseline
# ==============================================================================
UNSEEN_VAL_SCENARIOS = [
    ScenarioSpec(name="unseen_small_static", seed=9001, num_batches=2, min_items=3, max_items=4),
    ScenarioSpec(name="unseen_small_inject", seed=9002, num_batches=2, min_items=2, max_items=3,
                 inject_time=12.0, inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")]),
    ScenarioSpec(name="unseen_large_5batch", seed=9003, num_batches=5, min_items=2, max_items=10),
]

print("\n=== Greedy Baseline ===")
greedy_results, _, _, _ = run_greedy_baselines(UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
for r in greedy_results:
    rate = r['delivered']/max(r['total_items'],1)
    print(f"  Greedy: {r['scenario']}: {r['delivered']}/{r['total_items']} ({rate:.1%})")
greedy_avg = np.mean([r['delivered']/max(r['total_items'],1) for r in greedy_results])
target = greedy_avg * 1.20
print(f"\nGreedy avg: {greedy_avg:.4f}, Target (20% over): {target:.4f}")

# ==============================================================================
# Load best checkpoint and adapt to new architecture
# ==============================================================================
print("\n=== Loading Best Checkpoint ===")
best_entry = max([e for e in load_index("weights") if e.get("unseen_deliv_rate")],
                 key=lambda e: e.get("unseen_deliv_rate", 0))
print(f"Loading v{best_entry['version']}: {best_entry['unseen_deliv_rate']:.4f}")
ckpt = load_checkpoint(best_entry["path"], device="cpu")

# Create new actor with obs_dim=52
actor = SymmetricPopSANActor(
    obs_dim=52, pop_size=4, hidden_dim=128, out_pop=8, substeps=4,
    use_bf16=False, env_max_v=0.6, env_max_w=2.0,
).to(device)

# Load weights and pad for new obs_dim
old_state = ckpt["actor_state_dict"]
new_state = actor.state_dict()

# Pad encoder.centers: [48,4] -> [52,4] (copy old, pad zeros for new dims)
if old_state["encoder.centers"].shape[0] == 48 and new_state["encoder.centers"].shape[0] == 52:
    padded = torch.zeros(52, 4, dtype=torch.float32)
    padded[:48] = old_state["encoder.centers"]
    new_state["encoder.centers"] = padded
    # Pad encoder.log_sigma similarly
    padded_sigma = torch.zeros(52, 4, dtype=torch.float32)
    padded_sigma[:48] = old_state["encoder.log_sigma"]
    new_state["encoder.log_sigma"] = padded_sigma
    # Pad fc_in.weight: [128,192] -> [128,208] (48*4=192, 52*4=208)
    if old_state["fc_in.weight"].shape[1] == 192 and new_state["fc_in.weight"].shape[1] == 208:
        padded_fc = torch.zeros(128, 208, dtype=torch.float32)
        padded_fc[:, :192] = old_state["fc_in.weight"]
        new_state["fc_in.weight"] = padded_fc
        # Pad fc_in.bias (keep old bias)
        new_state["fc_in.bias"] = old_state["fc_in.bias"]

# Load adapted weights
actor.load_state_dict(new_state)
actor.init_rl_log_std()  # Reset log_std to [-1,-1]

# Create new critic with robot_id conditioning
critic = CentralizedCritic(state_dim=64, hidden_dim=256, num_robots=6).to(device)
old_critic = ckpt["critic_state_dict"]
new_critic = critic.state_dict()

# Pad critic input: [256,64] -> [256,70] (64 + 6 robot_id)
if old_critic["net.0.weight"].shape[1] == 64 and new_critic["net.0.weight"].shape[1] == 70:
    padded = torch.zeros(256, 70, dtype=torch.float32)
    padded[:, :64] = old_critic["net.0.weight"]
    new_critic["net.0.weight"] = padded
    new_critic["net.0.bias"] = old_critic["net.0.bias"]
    # Copy remaining layers
    new_critic["net.2.weight"] = old_critic["net.2.weight"]
    new_critic["net.2.bias"] = old_critic["net.2.bias"]
    new_critic["net.4.weight"] = old_critic["net.4.weight"]
    new_critic["net.4.bias"] = old_critic["net.4.bias"]

critic.load_state_dict(new_critic)

print(f"Actor loaded from v{best_entry['version']} with obs_dim=52 padding")
print(f"Critic loaded from v{best_entry['version']} with robot_id conditioning")

# ==============================================================================
# Evaluation function
# ==============================================================================
@torch.no_grad()
def evaluate(actor, scenarios, num_robots=6, max_time=120.0):
    base_env = GPUWarehouseEnvOptionB(
        batch_size=len(scenarios), scenarios=scenarios, num_robots=num_robots,
        max_time=max_time, device=str(device),
    )
    env = FixedOptionBEnvWrapper(base_env, enable_shaping=False)
    local_obs, _ = env.reset()
    state = actor.init_state(len(scenarios) * num_robots, device=device)
    actor.eval()
    n_steps = int(round(max_time / env.dt))
    for step in range(n_steps):
        act_norm, _, state = actor.act_norm(local_obs.view(-1, 52), state, deterministic=True)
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

# Evaluate loaded checkpoint
print("\n=== Evaluate Loaded Checkpoint ===")
val_before = evaluate(actor, UNSEEN_VAL_SCENARIOS)
print(f"  Before fine-tuning: {val_before['deliv_rate']:.4f}")
for ps in val_before["per_scenario"]:
    print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

# ==============================================================================
# Fine-tune with MAPPO
# ==============================================================================
print("\n=== Fine-tuning with MAPPO ===")

# Create training environments
B_TRAIN = 8  # Small batch for VRAM safety
scenarios = [ScenarioSpec(name=f'ft_{i}', seed=2000+i*7, num_batches=2, min_items=2, max_items=6)
             for i in range(B_TRAIN)]
base_env = GPUWarehouseEnvOptionB(batch_size=B_TRAIN, scenarios=scenarios, num_robots=6,
                                   max_time=120.0, device=str(device))
env = FixedOptionBEnvWrapper(base_env, dist_shaping_coef=0.6, pickup_bonus=2.0,
                              delivery_bonus=10.0, omega_penalty_coef=0.002, enable_shaping=True)

mappo_cfg = MAPPOConfig(gamma=0.99, gae_lambda=0.95, clip_eps=0.2, vf_coef=0.5,
                         ent_coef=0.005, actor_lr=1e-4, critic_lr=3e-4,
                         max_grad_norm=0.5, chunk_len=24, ppo_epochs=2, use_bf16=False)

actor_opt = torch.optim.Adam(actor.parameters(), lr=mappo_cfg.actor_lr)
critic_opt = torch.optim.Adam(critic.parameters(), lr=mappo_cfg.critic_lr)

rollout_T = 600  # 30s per rollout
max_updates = 200

best_val_rate = val_before["deliv_rate"]
for u in range(max_updates):
    local_obs, global_state = env.reset()
    actor_state = actor.init_state(B_TRAIN * 6, device=device)
    robot_ids = (torch.arange(B_TRAIN * 6, device=device) % 6).long()

    obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], [], []
    actor.eval()
    critic.eval()

    with torch.no_grad():
        for t in range(rollout_T):
            obs_flat = local_obs.view(-1, 52)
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
    rewards = torch.stack(rew_buf, dim=0)
    dones = torch.stack(done_buf, dim=0)
    values = torch.stack(val_buf, dim=0)

    # GAE
    gae = torch.zeros(B_R, device=device)
    advantages = torch.zeros(T_actual, B_R, device=device)
    returns = torch.zeros(T_actual, B_R, device=device)
    next_v = critic(next_st_flat if 'next_st_flat' in locals() else st_buf[-1], robot_ids).squeeze(-1) if T_actual > 0 else torch.zeros(B_R, device=device)
    next_st_flat = st_buf[-1] if st_buf else torch.zeros(B_R, 64, device=device)

    for t in reversed(range(T_actual)):
        v_next = next_v if t == T_actual - 1 else values[t + 1]
        delta = rewards[t] + mappo_cfg.gamma * (1 - dones[t].float()) * v_next - values[t]
        gae = delta + mappo_cfg.gamma * mappo_cfg.gae_lambda * (1 - dones[t].float()) * gae
        advantages[t] = gae
        returns[t] = gae + values[t]

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # PPO update
    actor.train()
    critic.train()
    snn_state = actor.init_state(B_R, device=device)

    for _ in range(mappo_cfg.ppo_epochs):
        for t0 in range(0, T_actual, mappo_cfg.chunk_len):
            t1 = min(T_actual, t0 + mappo_cfg.chunk_len)
            snn_state = tuple(s.detach() for s in snn_state)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)

            pi_loss_c, v_loss_c, ent_c = 0.0, 0.0, 0.0
            for k in range(t0, t1):
                lp, ent, next_snn = actor.evaluate_norm(obs_buf[k], snn_state, act_buf[k])
                snn_state = actor.reset_state_on_done(next_snn, dones[k].bool())
                ratio = torch.exp((lp - lp_buf[k]).clamp(-10.0, 10.0))
                surr1 = ratio * advantages[k]
                surr2 = torch.clamp(ratio, 1-mappo_cfg.clip_eps, 1+mappo_cfg.clip_eps) * advantages[k]
                pi_loss_c += -torch.min(surr1, surr2).mean() - mappo_cfg.ent_coef * ent.mean()
                v_pred = critic(st_buf[k], (torch.arange(B_R, device=device) % 6).long()).squeeze(-1)
                v_loss_c += F.mse_loss(v_pred, returns[k])
                ent_c += ent.mean()

            chunk_n = float(t1 - t0)
            loss = (pi_loss_c/chunk_n) + mappo_cfg.vf_coef * (v_loss_c/chunk_n) - mappo_cfg.ent_coef * (ent_c/chunk_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), mappo_cfg.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), mappo_cfg.max_grad_norm)
            actor_opt.step()
            critic_opt.step()

    # Evaluate
    if (u + 1) % 10 == 0 or u == 0:
        val_res = evaluate(actor, UNSEEN_VAL_SCENARIOS)
        print(f"  Update {u+1}: deliv_rate={val_res['deliv_rate']:.4f}")
        for ps in val_res["per_scenario"]:
            print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

        if val_res["deliv_rate"] > best_val_rate:
            best_val_rate = val_res["deliv_rate"]
            ckpt_path = save_option_b_checkpoint(actor, critic, mappo_cfg, "finetune",
                                                  val_res["deliv_rate"], val_res["deliv_rate"], 0,
                                                  weights_dir="/home/andy/snn_project/weights")
            print(f"    [SAVE] v{ckpt_path['version']}: deliv={val_res['deliv_rate']:.4f}")

        if val_res["deliv_rate"] >= target:
            print(f"\n*** TARGET MET! {val_res['deliv_rate']:.4f} >= {target:.4f} ***")
            break

print(f"\n=== Final: {best_val_rate:.4f} vs target {target:.4f} ===")
print(f"MEETS 20% TARGET: {best_val_rate >= target}")
