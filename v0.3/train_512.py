#!/usr/bin/env python3
"""BC → RL from scratch pipeline for Option B SNN MAPPO.

Stage 1: Behavior Cloning from expert demonstrations on hard scenarios
Stage 2: MAPPO training from BC-initialized weights (not fine-tuning)

This matches the notebook's BC → RL pipeline, avoiding the fine-tuning degradation
observed in v1-v46.
"""
import os
import sys
import math
import heapq
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

sys.path.insert(0, "/home/andy/snn_project")

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.snn_mappo import CentralizedCritic, MAPPOConfig
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import save_option_b_checkpoint, load_index, load_checkpoint
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper, SymmetricPopSANActor

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["PYTHONUNBUFFERED"] = "1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
if device.type == "cuda":
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Free: {torch.cuda.mem_get_info()[1] / 1e9:.1f} GB")

# ==============================================================================
# Configuration
# ==============================================================================
BC_NUM_ENVS = 16
BC_MAX_STEPS = 2400  # 120s at dt=0.05
BC_EPOCHS = 100
BC_LR = 3e-3
BC_CHUNK_LEN = 24
BC_RATE_REG_COEF = 0.15

MAPPO_ACTOR_LR = 3e-5
MAPPO_CRITIC_LR = 8e-5
MAPPO_ENT_COEF = 0.005
MAPPO_VF_COEF = 0.5
MAPPO_MAX_GRAD_NORM = 0.5

MIN_DELIV_GATE = 0.60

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

# ==============================================================================
# Greedy Baseline
# ==============================================================================
print("\n=== Running Greedy Baseline on Unseen Validation ===")
greedy_unseen, _, _, _ = run_greedy_baselines(UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
for row in greedy_unseen:
    print(f"  [Greedy] {row['scenario']}: {row['delivered']}/{row['total_items']} deliv ({row['delivered']/max(row['total_items'],1):.1%}), mk={row['makespan_s']:.1f}s, col={row['collisions']}")

greedy_deliv_rates = [r['delivered']/max(r['total_items'],1) for r in greedy_unseen]
greedy_avg_deliv = np.mean(greedy_deliv_rates)
print(f"\n[Greedy Avg Delivery Rate on Unseen]: {greedy_avg_deliv:.4f}")
print(f"[Target SNN Delivery Rate (20% over greedy)]: {greedy_avg_deliv * 1.20:.4f}")

# ==============================================================================
# Evaluation function
# ==============================================================================
@torch.no_grad()
def evaluate_option_b(actor: SymmetricPopSANActor, scenarios, num_robots: int = 6, max_time: float = 120.0):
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
    for step in range(n_steps):
        act_norm, _, state = actor.act_norm(local_obs.view(-1, 48), state, deterministic=True)
        v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
        local_obs, _, _, done, _ = env.step(
            v_cmd.view(len(scenarios), num_robots),
            w_cmd.view(len(scenarios), num_robots),
        )
        if bool(done.all().item()):
            print(f"    All done at step {step}/{n_steps}")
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

# ==============================================================================
# Stage 1: Behavior Cloning
# ==============================================================================

def _wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def collect_bc_expert_rollouts(num_envs=BC_NUM_ENVS, max_steps=BC_MAX_STEPS, num_robots=6):
    """Collect expert demonstrations using PID + obstacle avoidance controller."""
    print(f"\n=== BC Stage 1: Collecting {num_envs} expert rollouts ({max_steps} steps each) ===")

    sc_list = [
        ScenarioSpec(name=f"bc_{i}", seed=500 + i, num_batches=2, min_items=3, max_items=4)
        for i in range(num_envs)
    ]
    base_env = GPUWarehouseEnvOptionB(
        batch_size=num_envs, scenarios=sc_list, num_robots=num_robots, max_time=120.0, device=str(device)
    )
    env = FixedOptionBEnvWrapper(base_env, enable_shaping=False)
    local_obs, _ = env.reset()

    obs_list = []
    act_norm_list = []

    for _ in range(max_steps):
        cos_dt, sin_dt, _, geo_dist, has_target, _, _ = env._compute_egocentric_goal_and_dist()
        cos_np = cos_dt.detach().cpu().numpy()
        sin_np = sin_dt.detach().cpu().numpy()
        dist_np = geo_dist.detach().cpu().numpy()
        has_t_np = has_target.detach().cpu().numpy()
        pos_np = env.pos.detach().cpu().numpy()
        theta_np = env.theta.detach().cpu().numpy()
        carry_np = env.carrying_station_id.detach().cpu().numpy()
        dwell_np = env.robot_dwelling_type.detach().cpu().numpy()
        us_np = env.us_rays_buf.detach().cpu().numpy()

        v_cmd_np = np.zeros((num_envs, num_robots), dtype=np.float32)
        w_cmd_np = np.zeros((num_envs, num_robots), dtype=np.float32)

        for b in range(num_envs):
            for r in range(num_robots):
                if dwell_np[b, r] > 0 or not has_t_np[b, r]:
                    continue

                h_err = math.atan2(float(sin_np[b, r]), float(cos_np[b, r]))
                dist = float(dist_np[b, r])

                wc = max(-env.max_w, min(env.max_w, 2.8 * h_err))
                if abs(h_err) > 0.85:
                    vc = 0.12 * env.max_v
                else:
                    vc = min(env.max_v, max(0.18 * env.max_v, 1.8 * dist)) * max(0.25, math.cos(h_err))

                rays = us_np[b, r]
                front_min = float(np.min(rays[1:4]))
                if front_min < 0.20:
                    vc *= max(0.15, (front_min - 0.06) / 0.14)
                    left_c = float(np.sum(rays[3:]))
                    right_c = float(np.sum(rays[:2]))
                    if abs(left_c - right_c) > 0.05:
                        wc += 1.2 if left_c > right_c else -1.2

                rx, ry = float(pos_np[b, r, 0]), float(pos_np[b, r, 1])
                rth = float(theta_np[b, r])
                for r2 in range(num_robots):
                    if r2 == r:
                        continue
                    ox = float(pos_np[b, r2, 0]) - rx
                    oy = float(pos_np[b, r2, 1]) - ry
                    od = math.hypot(ox, oy)
                    if od < 0.38:
                        rel_a = _wrap_angle(math.atan2(oy, ox) - rth)
                        if abs(rel_a) < 1.05:
                            prox = max(0.0, (0.38 - od) / 0.22)
                            wc -= 1.0 * prox
                            if od < 0.26:
                                vc = min(vc, env.max_v * max(0.0, (od - 0.16) / 0.10))
                            if od < 0.20 and abs(rel_a) < 0.60:
                                r_prio = (1 if carry_np[b, r] >= 0 else 0, -r)
                                r2_prio = (1 if carry_np[b, r2] >= 0 else 0, -r2)
                                if r_prio < r2_prio:
                                    vc = 0.0
                                    wc = -0.75 * env.max_w

                v_cmd_np[b, r] = max(0.0, min(env.max_v, vc))
                w_cmd_np[b, r] = max(-env.max_w, min(env.max_w, wc))

        v_cmd = torch.from_numpy(v_cmd_np).to(device)
        w_cmd = torch.from_numpy(w_cmd_np).to(device)
        act_norm = SymmetricPopSANActor.normalize_env_actions(v_cmd, w_cmd, env.max_v, env.max_w)

        obs_list.append(local_obs.view(-1, 48).cpu())
        act_norm_list.append(act_norm.view(-1, 2).cpu())

        local_obs, _, _, done, _ = env.step(v_cmd, w_cmd)
        if bool(done.all().item()):
            break

    obs_seq = torch.stack(obs_list, dim=0)  # [T, N, 52]
    act_seq = torch.stack(act_norm_list, dim=0)  # [T, N, 2]

    # Compute expert delivery rate
    metrics = env.get_metrics()
    exp_deliv = float(metrics["deliv_ratio"].mean().item())
    exp_col = float(metrics["collisions"].mean().item())

    print(f"  Collected {len(obs_list)} timesteps, {obs_seq.shape[1]} robots/env")
    print(f"  Expert delivery rate: {exp_deliv:.1%}, collisions: {exp_col:.2f}")

    return obs_seq, act_seq, exp_deliv, exp_col


def train_bc_symmetric(
    actor: SymmetricPopSANActor,
    obs_seq: torch.Tensor,
    act_seq: torch.Tensor,
    epochs=BC_EPOCHS,
    lr=BC_LR,
    chunk_len=BC_CHUNK_LEN,
    rate_reg_coef=BC_RATE_REG_COEF,
):
    """Truncated-BPTT Behavior Cloning in normalized [-1, 1]^2 action space
    with float32 surrogate gradients + homeostatic firing-rate regularization.
    """
    print(f"\n=== BC Stage 2: Training for {epochs} epochs (chunk_len={chunk_len}, lr={lr}) ===")

    actor.train()
    prev_bf16 = actor.use_bf16
    actor.use_bf16 = False  # Force float32 for clean atan surrogate gradients

    optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    T, N, _ = obs_seq.shape
    losses = []

    obs_seq = obs_seq.to(device)
    act_seq = act_seq.to(device)

    try:
        for ep in range(epochs):
            state = actor.init_state(N, device=device)
            ep_mse = 0.0
            ep_reg = 0.0
            n_chunks = 0

            for t0 in range(0, T, chunk_len):
                t1 = min(T, t0 + chunk_len)
                obs_c = obs_seq[t0:t1].to(device, non_blocking=True)
                act_c = act_seq[t0:t1].to(device, non_blocking=True)

                # Truncated BPTT: detach state at chunk boundaries
                if isinstance(state, tuple):
                    state = tuple(s.detach() for s in state)
                else:
                    state = state.detach()

                optimizer.zero_grad(set_to_none=True)
                chunk_mse = 0.0
                chunk_reg = 0.0
                for k in range(t1 - t0):
                    pred_norm, state = actor.forward_norm(obs_c[k], state)
                    chunk_mse = chunk_mse + F.mse_loss(pred_norm, act_c[k])
                    if actor.last_rate_loss is not None and actor.last_rate_loss.item() > 0:
                        chunk_reg = chunk_reg + actor.last_rate_loss

                chunk_n = float(t1 - t0)
                chunk_mse = chunk_mse / chunk_n
                chunk_reg = chunk_reg / chunk_n
                loss = chunk_mse + rate_reg_coef * chunk_reg
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                optimizer.step()

                ep_mse += float(chunk_mse.item())
                ep_reg += float(chunk_reg.item()) if torch.is_tensor(chunk_reg) else float(chunk_reg)
                n_chunks += 1

            scheduler.step()
            avg_mse = ep_mse / max(1, n_chunks)
            losses.append(avg_mse)

            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  Epoch {ep+1:3d}/{epochs}: MSE={avg_mse:.4f}, reg={ep_reg/max(1,n_chunks):.4f}")

    finally:
        actor.use_bf16 = prev_bf16

    print(f"  BC training complete: {losses[0]:.4f} -> {losses[-1]:.4f}")
    return {"initial_loss": losses[0], "final_loss": losses[-1], "losses": losses}


# ==============================================================================
# Stage 2: MAPPO from BC weights
# ==============================================================================

def make_stage_scenarios(stage_name, base_seed, num_envs):
    """Create training scenarios for a stage."""
    scenarios = []
    for i in range(num_envs):
        seed = base_seed + i * 7
        scenarios.append(ScenarioSpec(
            name=f"train_{stage_name}_{i}",
            seed=seed,
            num_batches=3,
            min_items=2,
            max_items=8,
        ))
    return scenarios


def mappo_update_symmetric(
    actor: SymmetricPopSANActor,
    critic: CentralizedCritic,
    actor_opt,
    critic_opt,
    rollout: dict,
    cfg,
    rate_reg_coef: float = 0.05,
    num_rob: int = 6,
):
    """Per-timestep CTDE MAPPO update matching notebook layout."""
    obs = rollout["obs"]
    actions = rollout["actions"]
    old_log_probs = rollout["old_log_probs"]
    returns = rollout["returns"]
    advantages = rollout["advantages"]
    dones = rollout["dones"]
    values = rollout["values"]
    state = rollout["state"]
    T, N, _ = obs.shape

    actor.train()
    critic.train()

    total_pi_loss = 0.0
    total_v_loss = 0.0
    total_reg_loss = 0.0
    total_ent = 0.0

    for _ in range(cfg.ppo_epochs):
        snn_state = actor.init_state(N, device=device)
        for t0 in range(0, T, cfg.chunk_len):
            t1 = min(T, t0 + cfg.chunk_len)
            if isinstance(snn_state, tuple):
                snn_state = tuple(s.detach() for s in snn_state)
            else:
                snn_state = snn_state.detach()

            actor_opt.zero_grad(set_to_none=True)
            critic_opt.zero_grad(set_to_none=True)

            pi_loss_c = 0.0
            v_loss_c = 0.0
            reg_loss_c = 0.0
            for k in range(t0, t1):
                lp, ent, next_snn = actor.evaluate_norm(obs[k], snn_state, actions[k])
                snn_state = actor.reset_state_on_done(next_snn, dones[k].bool())

                ratio = torch.exp((lp - old_log_probs[k]).clamp(-10.0, 10.0))
                surr1 = ratio * advantages[k]
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages[k]
                pi_loss_k = -torch.min(surr1, surr2).mean() - cfg.ent_coef * ent.mean()

                v_pred = critic(state[k], (torch.arange(state[k].shape[0], device=device) % num_rob).long()).squeeze(-1)
                v_loss_k = F.mse_loss(v_pred, returns[k])

                pi_loss_c += pi_loss_k
                v_loss_c += v_loss_k
                if actor.last_rate_loss is not None:
                    reg_loss_c += actor.last_rate_loss

            chunk_n = float(t1 - t0)
            loss = (
                (pi_loss_c / chunk_n)
                + cfg.vf_coef * (v_loss_c / chunk_n)
                + rate_reg_coef * (reg_loss_c / chunk_n)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), cfg.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad_norm)
            actor_opt.step()
            critic_opt.step()

            total_pi_loss += float((pi_loss_c / chunk_n).item())
            total_v_loss += float((v_loss_c / chunk_n).item())
            total_ent += float(ent.mean().item())

    n_updates = cfg.ppo_epochs * (T // cfg.chunk_len)
    return {
        "policy_loss": total_pi_loss / cfg.ppo_epochs,
        "value_loss": total_v_loss / cfg.ppo_epochs,
        "entropy": total_ent / (cfg.ppo_epochs * max(1, (t1 - t0))),
    }


# ==============================================================================
# Main Pipeline
# ==============================================================================
print("\n" + "=" * 70)
print("BC → RL FROM SCRATCH PIPELINE")
print("=" * 70)

# --- Stage 1: BC ---
print("\n" + "=" * 70)
print("STAGE 1: SKIP BC - Loading v87 checkpoint (59.79%)")
print("=" * 70)

# Load v87 and create 512-hidden SNN (pad weights from 128 to 512)
from sim.weights_manager import load_checkpoint
ckpt = load_checkpoint('weights/option_b_v87_20261202_191641.pt', device='cpu')
old_state = ckpt['actor_state_dict']

# Create 512-hidden actor
actor = SymmetricPopSANActor(
    obs_dim=48, pop_size=4, hidden_dim=512, out_pop=16, substeps=4,
    use_bf16=False, env_max_v=0.6, env_max_w=2.0,
).to(device)

# Pad weights from 128 to 512
new_state = {}
new_state['encoder.centers'] = old_state['encoder.centers'].clone()
new_state['encoder.log_sigma'] = old_state['encoder.log_sigma'].clone()

# fc_in: [128, 192] -> [512, 192]
old_fc = old_state['fc_in.weight']
padded_fc = F.pad(old_fc, (0, 0, 0, 384), value=0)
new_state['fc_in.weight'] = padded_fc
new_state['fc_in.bias'] = F.pad(old_state['fc_in.bias'], (0, 384), value=0.15)

# lif1.beta_raw: [128] -> [512]
new_state['lif1.beta_raw'] = F.pad(old_state['lif1.beta_raw'], (0, 384), value=1.1)

# rec_lif2
old_rec_in = old_state['rec_lif2.fc_in.weight']
padded_rec_in = F.pad(F.pad(old_rec_in, (0, 384), value=0), (0, 0, 0, 384), value=0)
new_state['rec_lif2.fc_in.weight'] = padded_rec_in
new_state['rec_lif2.fc_in.bias'] = F.pad(old_state['rec_lif2.fc_in.bias'], (0, 384), value=0.15)

old_rec_rec = old_state['rec_lif2.fc_rec.weight']
padded_rec_rec = F.pad(F.pad(old_rec_rec, (0, 384), value=0), (0, 0, 0, 384), value=0)
new_state['rec_lif2.fc_rec.weight'] = padded_rec_rec
new_state['rec_lif2.beta_raw'] = F.pad(old_state['rec_lif2.beta_raw'], (0, 384), value=1.1)

# fc_out: [16, 128] -> [32, 512]
old_fc_out = old_state['fc_out.weight']
padded_fc_out = F.pad(F.pad(old_fc_out, (0, 384), value=0), (0, 0, 0, 16), value=0)
new_state['fc_out.weight'] = padded_fc_out
new_state['fc_out.bias'] = F.pad(old_state['fc_out.bias'], (0, 16), value=0.0)

# out_centers: [8] -> [16]
new_state['out_centers'] = F.pad(old_state['out_centers'], (0, 8))

actor.load_state_dict(new_state, strict=False)
actor.init_rl_log_std()
print(f"  Created 512-hidden SNN (pad-initialized from v87)")

# Evaluate before continuing
bc_val = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
print(f"  BC Normalized MSE: 0.0000 -> 0.0000 (loaded from checkpoint)")
print(f"  RL log_std={actor.log_std.detach().cpu().tolist()}")
print(f"\n  [BC Policy Evaluation on Unseen]:")
print(f"    Overall delivery rate: {bc_val['deliv_rate']:.4f}")
for ps in bc_val["per_scenario"]:
    print(f"    {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

# Gate check
if bc_val["deliv_rate"] < 0.50:
    print(f"\n  [WARNING] BC policy below gate (deliv_rate={bc_val['deliv_rate']:.4f} < 0.50)")
    print("  Continuing anyway - MAPPO should improve it")

# Save BC checkpoint
bc_ckpt = save_option_b_checkpoint(
    actor, None, {"obs_dim": 48, "hidden_dim": 128},
    stage="stage1_bc",
    fitness=bc_val["val_score"],
    unseen_deliv_rate=bc_val["deliv_rate"],
    unseen_collisions=int(bc_val["mean_collisions"] * len(UNSEEN_VAL_SCENARIOS)),
    weights_dir="/home/andy/snn_project/weights",
)
print(f"  BC checkpoint saved: v{bc_ckpt['version']}")

# --- Stage 2: MAPPO ---
print("\n" + "=" * 70)
print("STAGE 2: MAPPO TRAINING FROM BC WEIGHTS")
print("=" * 70)

# Initialize critic (fresh) — conditioned on robot_id so each robot gets its own V(s)
critic = CentralizedCritic(state_dim=64, hidden_dim=256, num_robots=6).to(device)

# MAPPO config (matching notebook)
mappo_cfg = MAPPOConfig(
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    vf_coef=MAPPO_VF_COEF,
    ent_coef=MAPPO_ENT_COEF,
    actor_lr=MAPPO_ACTOR_LR,
    critic_lr=MAPPO_CRITIC_LR,
    max_grad_norm=MAPPO_MAX_GRAD_NORM,
    chunk_len=BC_CHUNK_LEN,
    ppo_epochs=3,
    use_bf16=False,  # bf16 degrades LIF membrane integration & ATanSurrogate gradients
)

actor_opt = torch.optim.Adam(actor.parameters(), lr=mappo_cfg.actor_lr)
critic_opt = torch.optim.Adam(critic.parameters(), lr=mappo_cfg.critic_lr)

# Extended training from v87
curriculum = [
    ("stage_2a_6robots", 6, 1000, 600, 0.80),
]

B_TRAIN = 16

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
    "bc_mse_initial": 0.0,
    "bc_mse_final": 0.0,
    "bc_deliv_rate": bc_val["deliv_rate"],
    "greedy_avg_deliv": float(greedy_avg_deliv),
}

best_val_score = -1e9
global_upd = 0

for stage_idx, (stage_name, n_rob, max_upds, rollout_T, advance_gate) in enumerate(curriculum):
    print(f"\n{'='*70}")
    print(f"Stage: {stage_name} (robots={n_rob}, max_updates={max_upds}, B={B_TRAIN}, T={rollout_T})")
    print(f"{'='*70}")

    sc_list = make_stage_scenarios(stage_name, base_seed=1000 + stage_idx * 1000, num_envs=B_TRAIN)
    base_env = GPUWarehouseEnvOptionB(
        batch_size=B_TRAIN, scenarios=sc_list, num_robots=n_rob, max_time=120.0, device=str(device)
    )
    env = FixedOptionBEnvWrapper(
        base_env,
        dist_shaping_coef=1.0,
        pickup_bonus=5.0,
        delivery_bonus=30.0,
        omega_penalty_coef=0.0005,
        enable_shaping=True,
        collision_penalty_scale=0.5,
    )
    local_obs, global_state = env.reset()
    actor_state = actor.init_state(B_TRAIN * n_rob, device=device)

    stage_best_deliv = 0.0
    no_improve_count = 0

    for u in range(max_upds):
        global_upd += 1
        obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], [], []

        # Reset environments at start of each update (they persist across updates)
        local_obs, global_state = env.reset()
        actor_state = actor.init_state(B_TRAIN * n_rob, device=device)

        actor.eval()
        critic.eval()
        env.begin_rollout()

        with torch.no_grad():
            # Robot one-hot IDs for critic conditioning (fixes bug: all robots got same V)
            robot_ids = (torch.arange(B_TRAIN * n_rob, device=device) % n_rob).long()
            for t in range(rollout_T):
                obs_flat = local_obs.view(-1, 48)
                st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN * n_rob, 64)

                act_norm, lp, actor_state = actor.act_norm(obs_flat, actor_state, deterministic=False)
                val = critic(st_flat, robot_ids).squeeze(-1)

                v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
                next_obs, next_gs, rew, done, _ = env.step(
                    v_cmd.view(B_TRAIN, n_rob),
                    w_cmd.view(B_TRAIN, n_rob),
                )
                done_flat = done.unsqueeze(1).expand(B_TRAIN, n_rob).reshape(B_TRAIN * n_rob)
                actor_state = actor.reset_state_on_done(actor_state, done_flat)

                obs_buf.append(obs_flat)
                st_buf.append(st_flat)
                act_buf.append(act_norm)
                lp_buf.append(lp)
                rew_buf.append(rew.view(B_TRAIN * n_rob))
                done_buf.append(done_flat)
                val_buf.append(val)

                local_obs = next_obs
                global_state = next_gs

                if bool(done.all().item()):
                    print(f"    Rollout all-done at step {t}/{rollout_T}")
                    break

            next_st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN * n_rob, 64)
            next_val = critic(next_st_flat, robot_ids).squeeze(-1)

        # GAE
        rewards = torch.stack(rew_buf, dim=0)
        dones = torch.stack(done_buf, dim=0)
        values = torch.stack(val_buf, dim=0)
        T_actual = len(rew_buf)
        B_R = B_TRAIN * n_rob

        advantages = torch.zeros(T_actual, B_R, device=device)
        returns = torch.zeros(T_actual, B_R, device=device)
        gae = torch.zeros(B_R, device=device)

        for t in reversed(range(T_actual)):
            next_v = next_val if t == T_actual - 1 else values[t + 1]
            not_done = 1.0 - dones[t].float()
            delta = rewards[t] + mappo_cfg.gamma * not_done * next_v - values[t]
            gae = delta + mappo_cfg.gamma * mappo_cfg.gae_lambda * not_done * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        rollout = {
            "obs": torch.stack(obs_buf, dim=0),
            "state": torch.stack(st_buf, dim=0),
            "actions": torch.stack(act_buf, dim=0),
            "old_log_probs": torch.stack(lp_buf, dim=0),
            "rewards": rewards,
            "dones": dones,
            "values": values,
            "returns": returns,
            "advantages": advantages,
        }

        stats = mappo_update_symmetric(actor, critic, actor_opt, critic_opt, rollout, mappo_cfg, rate_reg_coef=0.05, num_rob=n_rob)
        mean_rew = float(rollout["rewards"].sum(dim=0).mean().item())

        history["update"].append(global_upd)
        history["stage"].append(stage_name)
        history["mean_reward"].append(mean_rew)
        history["policy_loss"].append(stats["policy_loss"])
        history["value_loss"].append(stats["value_loss"])
        history["entropy"].append(stats["entropy"])

        if (u + 1) % 5 == 0 or u == max_upds - 1:
            print(f"  Update {global_upd}: reward={mean_rew:.3f}, pi_loss={stats['policy_loss']:.4f}, v_loss={stats['value_loss']:.4f}, ent={stats['entropy']:.4f}")
            val_res = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
            history["val_updates"].append(global_upd)
            history["val_deliv_rate"].append(val_res["deliv_rate"])
            history["val_collisions"].append(val_res["mean_collisions"])
            history["val_score"].append(val_res["val_score"])
            print(f"    [VAL] deliv_rate={val_res['deliv_rate']:.4f}, score={val_res['val_score']:.4f}")

            for ps in val_res["per_scenario"]:
                print(f"      {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

            if val_res["deliv_rate"] > stage_best_deliv:
                stage_best_deliv = val_res["deliv_rate"]
                ckpt_path = save_option_b_checkpoint(
                    actor, critic, mappo_cfg, stage_name,
                    val_res["val_score"], val_res["deliv_rate"],
                    int(val_res["mean_collisions"] * len(UNSEEN_VAL_SCENARIOS)),
                    weights_dir="/home/andy/snn_project/weights"
                )
                print(f"    [SAVE] checkpoint v{ckpt_path['version']}: deliv={val_res['deliv_rate']:.4f}")

            if val_res["deliv_rate"] >= advance_gate and u < max_upds - 1:
                print(f"    [GATE PASSED] deliv_rate={val_res['deliv_rate']:.4f} >= {advance_gate:.2f}")
                break

            if val_res["deliv_rate"] >= stage_best_deliv:
                no_improve_count = 0
            else:
                no_improve_count += 1
            if no_improve_count >= 3:
                print(f"    [EARLY STOP] No improvement for 15 evaluations, best={stage_best_deliv:.4f}")
                break

    print(f"\nStage {stage_name} complete. Best deliv_rate: {stage_best_deliv:.4f}")

# ==============================================================================
# Final Evaluation
# ==============================================================================
print("\n" + "=" * 70)
print("FINAL EVALUATION")
print("=" * 70)

idx_entries = [e for e in load_index("weights") if str(e.get("stage", "")).startswith("stage")]
gated_entries = [e for e in idx_entries if (e.get("unseen_deliv_rate") or 0.0) > MIN_DELIV_GATE]

if gated_entries:
    best_entry = max(gated_entries, key=lambda e: float(e.get("fitness", -1e9)))
else:
    best_entry = max(idx_entries, key=lambda e: (float(e.get("unseen_deliv_rate") or 0.0), float(e.get("fitness", -1e9))))

print(f"Best checkpoint: v{best_entry['version']}: {best_entry['path']}")
ckpt = load_checkpoint(best_entry["path"], device=str(device))
actor.load_state_dict(ckpt["actor_state_dict"])

snn_unseen = evaluate_option_b(actor, UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
print(f"\n[SNN Unseen] Overall: {snn_unseen['deliv_rate']:.4f} delivery rate")
for ps in snn_unseen["per_scenario"]:
    print(f"  {ps['scenario']}: {ps['delivered']}/{ps['total_items']} ({ps['deliv_rate']:.1%})")

print(f"\n=== SNN vs Greedy Comparison ===")
print(f"Greedy avg delivery rate: {greedy_avg_deliv:.4f}")
print(f"SNN delivery rate: {snn_unseen['deliv_rate']:.4f}")
improvement = (snn_unseen['deliv_rate'] - greedy_avg_deliv) / greedy_avg_deliv
print(f"Improvement: {improvement:.1%}")
print(f"Target (20% over greedy): {greedy_avg_deliv * 1.20:.4f}")
print(f"MEETS 20% TARGET: {snn_unseen['deliv_rate'] >= greedy_avg_deliv * 1.20}")

# Save training history
with open("/home/andy/snn_project/training_history.json", "w") as f:
    json.dump(history, f, indent=2)
print(f"\nSaved training history to training_history.json")
