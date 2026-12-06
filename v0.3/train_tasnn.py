#!/usr/bin/env python3
"""Train TA-SNN (Temporal-Attention SNN) - Feedforward policy with observation history.

Uses the proven train_bc_rl.py training loop structure with TA-SNN actor.
"""
import os, sys, json, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/andy/snn_project")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.snn_mappo import CentralizedCritic, TASNNActor
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import save_option_b_checkpoint, load_checkpoint
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper

device = torch.device("cuda")
print(f"Device: {device} | VRAM free: {torch.cuda.mem_get_info()[1]/1e9:.1f} GB")

# ==============================================================================
# Configuration
# ==============================================================================
UNSEEN_SCENARIOS = [
    ScenarioSpec(name="unseen_small_static", seed=9001, num_batches=2, min_items=3, max_items=4),
    ScenarioSpec(name="unseen_small_inject", seed=9002, num_batches=2, min_items=2, max_items=3,
                 inject_time=12.0, inject_items=[("virginia", "primary_line_1"), ("burley", "primary_line_2")]),
    ScenarioSpec(name="unseen_large_5batch", seed=9003, num_batches=5, min_items=2, max_items=10),
]

B_TRAIN = 8
ROLLOUT_T = 600
MAX_UPDATES = 1000
ACTOR_LR = 3e-5
CRITIC_LR = 8e-5
ENT_COEF = 0.005
VF_COEF = 0.5
MAX_GRAD_NORM = 0.5
CHUNK_LEN = 24
PPO_EPOCHS = 3
HISTORY_LEN = 4  # Current + 3 previous observations
HIDDEN_DIM = 512
NUM_LAYERS = 4

# ==============================================================================
# Greedy Baseline
# ==============================================================================
print("\n=== Greedy Baseline ===")
greedy_results, _, _, _ = run_greedy_baselines(UNSEEN_SCENARIOS, num_robots=6, max_time=120.0)
for r in greedy_results:
    rate = r['delivered']/max(r['total_items'],1)
    print(f"  Greedy: {r['scenario']}: {r['delivered']}/{r['total_items']} ({rate:.1%})")
greedy_avg = np.mean([r['delivered']/max(r['total_items'],1) for r in greedy_results])
target = greedy_avg * 1.20
print(f"Greedy avg: {greedy_avg:.4f}, Target (20% over): {target:.4f}")

# ==============================================================================
# Evaluation
# ==============================================================================
@torch.no_grad()
def evaluate(actor, scenarios, num_robots=6, max_time=120.0):
    base_env = GPUWarehouseEnvOptionB(batch_size=len(scenarios), scenarios=scenarios,
                                       num_robots=num_robots, max_time=max_time, device=str(device))
    env = FixedOptionBEnvWrapper(base_env, enable_shaping=False)
    local_obs, _ = env.reset()
    B_R = len(scenarios) * num_robots
    history = actor.init_history(B_R, device=device)
    actor.eval()
    n_steps = int(round(max_time / env.dt))
    for step in range(n_steps):
        obs_flat = local_obs.view(-1, 48)
        act_norm, _, mu, history = actor.act_norm(obs_flat, history, deterministic=True)
        v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
        local_obs, _, _, done, _ = env.step(v_cmd.view(len(scenarios), num_robots),
                                             w_cmd.view(len(scenarios), num_robots))
        # Expand done to match history batch size
        if done.dim() == 1:
            done_flat = done.unsqueeze(1).expand(-1, num_robots).reshape(-1)
        else:
            done_flat = done.reshape(-1)
        history = actor.reset_state_on_done(history, done_flat)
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
# Create TA-SNN Actor
# ==============================================================================
print(f"\n=== Creating TA-SNN (hidden={HIDDEN_DIM}, history={HISTORY_LEN}, layers={NUM_LAYERS}) ===")
actor = TASNNActor(obs_dim=48, pop_size=4, history_len=HISTORY_LEN,
                    hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS,
                    max_v=0.6, max_w=2.0).to(device)
print(f"  Params: {sum(p.numel() for p in actor.parameters()):,}")

critic = CentralizedCritic(state_dim=64, hidden_dim=256, num_robots=6).to(device)

# Evaluate before training
val_before = evaluate(actor, UNSEEN_SCENARIOS)
print(f"Before training: {val_before['deliv_rate']:.4f}")
for ps in val_before["per_scenario"]:
    print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

# ==============================================================================
# Optimizers
# ==============================================================================
actor_opt = torch.optim.Adam(actor.parameters(), lr=ACTOR_LR, weight_decay=1e-5)
critic_opt = torch.optim.Adam(critic.parameters(), lr=CRITIC_LR, weight_decay=1e-5)
actor_sched = torch.optim.lr_scheduler.CosineAnnealingLR(actor_opt, T_max=MAX_UPDATES, eta_min=ACTOR_LR*0.1)
critic_sched = torch.optim.lr_scheduler.CosineAnnealingLR(critic_opt, T_max=MAX_UPDATES, eta_min=CRITIC_LR*0.1)

# Training history
history_log = {"update": [], "policy_loss": [], "value_loss": [], "entropy": [],
               "val_updates": [], "val_deliv_rate": [], "val_per_scenario": []}
best_val_rate = val_before["deliv_rate"]
best_update = 0
best_actor_state = {k: v.clone() for k, v in actor.state_dict().items()}
best_critic_state = {k: v.clone() for k, v in critic.state_dict().items()}

print(f"\n=== Training TA-SNN (B={B_TRAIN}, T={ROLLOUT_T}) ===")
print(f"Target: {target:.4f} | Best so far: {best_val_rate:.4f}")

for u in range(MAX_UPDATES):
    # Reset env
    sc_list = [ScenarioSpec(name=f'train_{i}', seed=4000+i*7, num_batches=2, min_items=2, max_items=6)
               for i in range(B_TRAIN)]
    base_env = GPUWarehouseEnvOptionB(batch_size=B_TRAIN, scenarios=sc_list, num_robots=6,
                                       max_time=120.0, device=str(device))
    env = FixedOptionBEnvWrapper(base_env, dist_shaping_coef=0.8, pickup_bonus=3.0,
                                  delivery_bonus=15.0, omega_penalty_coef=0.0005, enable_shaping=True)
    local_obs, global_state = env.reset()
    actor_state = actor.init_history(B_TRAIN * 6, device=device)
    robot_ids = (torch.arange(B_TRAIN * 6, device=device) % 6).long()

    # Collect rollout
    obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf, hist_buf = [], [], [], [], [], [], [], []
    actor.eval()
    critic.eval()
    with torch.no_grad():
        for t in range(ROLLOUT_T):
            obs_flat = local_obs.view(-1, 48)
            st_flat = global_state.unsqueeze(1).expand(B_TRAIN, 6, 64).reshape(B_TRAIN*6, 64)
            act_norm, lp, mu, actor_state = actor.act_norm(obs_flat, actor_state, deterministic=False)
            val = critic(st_flat, robot_ids).squeeze(-1)
            v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
            next_obs, next_gs, rew, done, _ = env.step(v_cmd.view(B_TRAIN, 6), w_cmd.view(B_TRAIN, 6))
            # Expand done to match history batch size
            if done.dim() == 1:
                done_flat = done.unsqueeze(1).expand(-1, 6).reshape(-1)
            else:
                done_flat = done.reshape(-1)
            actor_state = actor.reset_state_on_done(actor_state, done_flat)
            obs_buf.append(obs_flat)
            st_buf.append(st_flat)
            act_buf.append(act_norm)
            lp_buf.append(lp)
            rew_buf.append(rew.view(B_TRAIN*6))
            done_buf.append(done_flat)
            val_buf.append(val)
            hist_buf.append(actor_state.clone())
            local_obs, global_state = next_obs, next_gs
            if bool(done.all().item()):
                break

    T_actual = len(rew_buf)
    B_R = B_TRAIN * 6
    if T_actual == 0:
        continue

    # GAE
    rewards = torch.stack(rew_buf, dim=0)
    dones = torch.stack(done_buf, dim=0)
    values = torch.stack(val_buf, dim=0)
    next_v = critic(st_buf[-1], robot_ids).squeeze(-1)
    gae = torch.zeros(B_R, device=device)
    advantages = torch.zeros(T_actual, B_R, device=device)
    returns = torch.zeros(T_actual, B_R, device=device)

    for t in reversed(range(T_actual)):
        v_next = next_v if t == T_actual - 1 else values[t + 1]
        not_done = 1.0 - dones[t].float()
        delta = rewards[t] + 0.99 * not_done * v_next - values[t]
        gae = delta + 0.99 * 0.95 * not_done * gae
        advantages[t] = gae
        returns[t] = gae + values[t]

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # PPO update using evaluate_norm (matches train_bc_rl.py structure)
    actor.train()
    critic.train()
    total_pi_loss = total_v_loss = total_ent = 0
    n_updates = 0

    for ep in range(PPO_EPOCHS):
        for t0 in range(0, T_actual, CHUNK_LEN):
            t1 = min(T_actual, t0 + CHUNK_LEN)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)

            pi_loss_c = v_loss_c = ent_c = 0.0
            # Initialize history for this chunk
            chunk_history = hist_buf[t0-1].clone() if t0 > 0 else torch.zeros(B_R, HISTORY_LEN - 1, 48, device=device)

            for k in range(t0, t1):
                lp, ent, chunk_history = actor.evaluate_norm(
                    obs_buf[k], chunk_history, act_buf[k])
                chunk_history = actor.reset_state_on_done(chunk_history, dones[k].bool())
                # Detach history to prevent graph accumulation across timesteps
                chunk_history = chunk_history.detach()

                ratio = torch.exp((lp - lp_buf[k]).clamp(-10.0, 10.0))
                pi_loss_c += -torch.min(ratio * advantages[k], torch.clamp(ratio, 0.85, 1.15) * advantages[k]).mean()
                v_pred = critic(st_buf[k].view(B_R, 64), robot_ids).squeeze(-1)
                v_loss_c += F.mse_loss(v_pred, returns[k])
                ent_c += ent.mean()

            chunk_n = float(t1 - t0)
            loss = (pi_loss_c / chunk_n) + VF_COEF * (v_loss_c / chunk_n) - ENT_COEF * (ent_c / chunk_n)
            loss.backward(retain_graph=True)  # retain_graph needed due to history tensor sharing across chunks
            torch.nn.utils.clip_grad_norm_(actor.parameters(), MAX_GRAD_NORM)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), MAX_GRAD_NORM)
            actor_opt.step()
            critic_opt.step()

            total_pi_loss += float((pi_loss_c / chunk_n).item())
            total_v_loss += float((v_loss_c / chunk_n).item())
            total_ent += float((ent_c / chunk_n).item())
            n_updates += 1

    actor_sched.step()
    critic_sched.step()

    mean_rew = float(rewards.sum(dim=0).mean().item())
    avg_pi = total_pi_loss / max(n_updates, 1)
    avg_vl = total_v_loss / max(n_updates, 1)
    avg_ent = total_ent / max(n_updates, 1)

    # Evaluation every 5 updates
    if (u + 1) % 5 == 0 or u == 0:
        val_res = evaluate(actor, UNSEEN_SCENARIOS)
        val_rate = val_res["deliv_rate"]
        history_log["update"].append(u+1)
        history_log["policy_loss"].append(avg_pi)
        history_log["value_loss"].append(avg_vl)
        history_log["entropy"].append(avg_ent)
        history_log["val_updates"].append(u+1)
        history_log["val_deliv_rate"].append(val_rate)
        history_log["val_per_scenario"].append([{"scenario": ps["scenario"], "deliv_rate": ps["deliv_rate"]} for ps in val_res["per_scenario"]])

        print(f"  Update {u+1:4d}: rew={mean_rew:.3f} pi={avg_pi:.4f} vl={avg_vl:.4f} ent={avg_ent:.4f} val={val_rate:.4f}")
        for ps in val_res["per_scenario"]:
            print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

        if val_rate > best_val_rate:
            best_val_rate = val_rate
            best_update = u + 1
            best_actor_state = {k: v.clone() for k, v in actor.state_dict().items()}
            best_critic_state = {k: v.clone() for k, v in critic.state_dict().items()}
            ckpt_path = save_option_b_checkpoint(actor, critic, None, "tasnn",
                                                  val_rate, val_rate, 0,
                                                  weights_dir="/home/andy/snn_project/weights")
            print(f"    [SAVE] v{ckpt_path['version']}: deliv={val_rate:.4f}")

        if val_rate >= target:
            print(f"\n*** TARGET MET! {val_rate:.4f} >= {target:.4f} ***")
            break

print(f"\n=== Final: {best_val_rate:.4f} (update {best_update}) vs target {target:.4f} ===")
print(f"MEETS 20% TARGET: {best_val_rate >= target}")

# Save history
with open("/home/andy/snn_project/training_history_tasnn.json", "w") as f:
    json.dump(history_log, f, indent=2)
print("Saved training_history_tasnn.json")
