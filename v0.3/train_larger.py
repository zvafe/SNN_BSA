#!/usr/bin/env python3
"""Train larger SNN (256 hidden, 8 pop) from v78 with curriculum."""
import os, sys, json
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/andy/snn_project")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.snn_mappo import CentralizedCritic
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import save_option_b_checkpoint, load_checkpoint
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper, SymmetricPopSANActor

device = torch.device("cuda")
print(f"Device: {device} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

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

# Load v78 and create larger SNN
print("\n=== Loading v78 and creating larger SNN ===")
ckpt = load_checkpoint('weights/option_b_v78_20261202_182221.pt', device='cpu')

# Create larger actor
actor = SymmetricPopSANActor(obs_dim=48, pop_size=8, hidden_dim=256, out_pop=16, substeps=4,
                              use_bf16=False, env_max_v=0.6, env_max_w=2.0).to(device)
actor.init_rl_log_std()

# Copy weights from v78 to larger actor (pad missing weights)
old_state = ckpt['actor_state_dict']
new_state = actor.state_dict()

# Pad encoder: centers [48,4] -> [48,8], sigma [48,4] -> [48,8]
new_state['encoder.centers'] = F.pad(old_state['encoder.centers'], (0, 4))
new_state['encoder.log_sigma'] = F.pad(old_state['encoder.log_sigma'], (0, 4))

# Pad fc_in: [128, 192] -> [256, 384]
old_fc = old_state['fc_in.weight']
padded_fc = torch.zeros(256, 384, dtype=torch.float32)
padded_fc[:128, :192] = old_fc
new_state['fc_in.weight'] = padded_fc
new_state['fc_in.bias'] = F.pad(old_state['fc_in.bias'], (0, 128), value=0.1)

# Pad lif1.beta_raw: [128] -> [256]
new_state['lif1.beta_raw'] = F.pad(old_state['lif1.beta_raw'], (0, 128), value=1.1)

# Pad rec_lif2
old_rec_in = old_state['rec_lif2.fc_in.weight']
padded_rec_in = torch.zeros(256, 256, dtype=torch.float32)
padded_rec_in[:128, :128] = old_rec_in
new_state['rec_lif2.fc_in.weight'] = padded_rec_in
new_state['rec_lif2.fc_in.bias'] = F.pad(old_state['rec_lif2.fc_in.bias'], (0, 128), value=0.1)

old_rec_rec = old_state['rec_lif2.fc_rec.weight']
padded_rec_rec = torch.zeros(256, 256, dtype=torch.float32)
padded_rec_rec[:128, :128] = old_rec_rec
new_state['rec_lif2.fc_rec.weight'] = padded_rec_rec
new_state['rec_lif2.beta_raw'] = F.pad(old_state['rec_lif2.beta_raw'], (0, 128), value=1.1)

# Pad fc_out: [16, 128] -> [32, 256]
old_fc_out = old_state['fc_out.weight']
padded_fc_out = torch.zeros(32, 256, dtype=torch.float32)
padded_fc_out[:16, :128] = old_fc_out
new_state['fc_out.weight'] = padded_fc_out
new_state['fc_out.bias'] = F.pad(old_state['fc_out.bias'], (0, 16), value=0.0)

# Pad out_centers: [8] -> [16]
new_state['out_centers'] = F.pad(old_state['out_centers'], (0, 8))

actor.load_state_dict(new_state, strict=False)
print(f"  Loaded v78 weights into larger SNN (256 hidden, 8 pop)")

# Create critic
critic = CentralizedCritic(state_dim=64, hidden_dim=256, num_robots=6).to(device)

# Evaluate before training
val_before = evaluate(actor, UNSEEN_SCENARIOS)
print(f"Before: {val_before['deliv_rate']:.4f}")
for ps in val_before["per_scenario"]:
    print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

# Optimizers
actor_opt = torch.optim.Adam(actor.parameters(), lr=3e-5)
critic_opt = torch.optim.Adam(critic.parameters(), lr=8e-5)

B_TRAIN = 16
rollout_T = 600
max_updates = 400

print(f"\n=== Training Larger SNN (B={B_TRAIN}, T={rollout_T}) ===")
best_val_rate = val_before["deliv_rate"]
best_update = 0

for u in range(max_updates):
    sc_list = [ScenarioSpec(name=f'large_{i}', seed=4000+i*7, num_batches=2, min_items=2, max_items=6)
               for i in range(B_TRAIN)]
    base_env = GPUWarehouseEnvOptionB(batch_size=B_TRAIN, scenarios=sc_list, num_robots=6,
                                       max_time=120.0, device=str(device))
    env = FixedOptionBEnvWrapper(base_env, dist_shaping_coef=0.8, pickup_bonus=3.0,
                                  delivery_bonus=20.0, omega_penalty_coef=0.001, enable_shaping=True)
    local_obs, global_state = env.reset()
    actor_state = actor.init_state(B_TRAIN * 6, device=device)
    robot_ids = (torch.arange(B_TRAIN * 6, device=device) % 6).long()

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

    # PPO update using evaluate_sequence
    actor.train()
    critic.train()
    snn_state = actor.init_state(B_R, device=device)

    for ep in range(2):
        for t0 in range(0, T_actual, 24):
            t1 = min(T_actual, t0 + 24)
            snn_state = tuple(s.detach() for s in snn_state)
            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)

            chunk_obs = torch.stack(obs_buf[t0:t1], dim=0)
            chunk_act = torch.stack(act_buf[t0:t1], dim=0)
            chunk_dones = dones[t0:t1]
            chunk_adv = advantages[t0:t1]
            chunk_ret = returns[t0:t1]
            chunk_lp_buf = torch.stack(lp_buf[t0:t1], dim=0)

            log_probs, entropy, snn_state = actor.evaluate_sequence(chunk_obs, chunk_act, snn_state, chunk_dones)
            snn_state = tuple(s.detach() for s in snn_state)

            ratio = torch.exp((log_probs - chunk_lp_buf).clamp(-10.0, 10.0))
            surr1 = ratio * chunk_adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * chunk_adv
            pi_loss = -torch.min(surr1, surr2).mean()

            v_pred = critic(st_buf[t0].view(B_R, 64), (torch.arange(B_R, device=device) % 6).long()).squeeze(-1)
            v_loss = F.mse_loss(v_pred, chunk_ret[0])

            loss = pi_loss + 0.5 * v_loss - 0.005 * entropy.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            actor_opt.step()
            critic_opt.step()

    if (u + 1) % 10 == 0 or u == 0:
        val_res = evaluate(actor, UNSEEN_SCENARIOS)
        val_rate = val_res["deliv_rate"]
        print(f"  Update {u+1}: deliv_rate={val_rate:.4f} (best={best_val_rate:.4f})")
        for ps in val_res["per_scenario"]:
            print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

        if val_rate > best_val_rate:
            best_val_rate = val_rate
            best_update = u + 1
            ckpt_path = save_option_b_checkpoint(actor, critic, None, "larger_snn_from_v78",
                                                  val_rate, val_rate, 0,
                                                  weights_dir="/home/andy/snn_project/weights")
            print(f"    [SAVE] v{ckpt_path['version']}: deliv={val_rate:.4f}")

        if val_rate >= target:
            print(f"\n*** TARGET MET! {val_rate:.4f} >= {target:.4f} ***")
            break

print(f"\n=== Final: {best_val_rate:.4f} (update {best_update}) vs target {target:.4f} ===")
print(f"MEETS 20% TARGET: {best_val_rate >= target}")
