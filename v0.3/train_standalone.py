#!/usr/bin/env python3
"""Standalone training script for Option B SNN MAPPO.
Reproduces the notebook training loop without Jupyter overhead.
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

# Add project root to path
sys.path.insert(0, "/home/andy/snn_project")

from sim.gpu_env_option_b import GPUWarehouseEnvOptionB
from sim.gpu_env import ScenarioSpec
from sim.snn_mappo import PopSANActor, CentralizedCritic, MAPPOConfig, MAPPOTrainer
from sim.snn_eons import run_greedy_baselines
from sim.weights_manager import save_option_b_checkpoint, load_index, load_checkpoint
from sim.world_map import WorldMap

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")
if device.type == "cuda":
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Free: {torch.cuda.mem_get_info()[1] / 1e9:.1f} GB")

# Import the wrapper (defines FixedOptionBEnvWrapper and SymmetricPopSANActor)
from sim.fixed_option_b_wrapper import FixedOptionBEnvWrapper, SymmetricPopSANActor

# ==============================================================================
# Configuration
# ==============================================================================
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

# Greedy baseline on unseen
print("\n=== Running Greedy Baseline on Unseen Validation ===")
greedy_unseen, _, _, _ = run_greedy_baselines(UNSEEN_VAL_SCENARIOS, num_robots=6, max_time=120.0)
for row in greedy_unseen:
    print(f"  [Greedy] {row['scenario']}: {row['delivered']}/{row['total_items']} deliv ({row['delivered']/max(row['total_items'],1):.1%}), mk={row['makespan_s']:.1f}s, col={row['collisions']}")

# Compute greedy average delivery rate
greedy_deliv_rates = [r['delivered']/max(r['total_items'],1) for r in greedy_unseen]
greedy_avg_deliv = np.mean(greedy_deliv_rates)
print(f"\n[Greedy Avg Delivery Rate on Unseen]: {greedy_avg_deliv:.4f}")
print(f"[Target SNN Delivery Rate (20% over greedy)]: {greedy_avg_deliv * 1.20:.4f}")

# ==============================================================================
# Evaluation function
# ==============================================================================
@torch.no_grad()
def evaluate_option_b(actor: SymmetricPopSANActor, scenarios, num_robots: int = 6, max_time: float = 120.0, record_traj: bool = False):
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
    trajs = [[] for _ in range(len(scenarios))]
    for step in range(n_steps):
        act_norm, _, state = actor.act_norm(local_obs.view(-1, 48), state, deterministic=True)
        v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
        local_obs, _, _, done, _ = env.step(
            v_cmd.view(len(scenarios), num_robots),
            w_cmd.view(len(scenarios), num_robots),
        )
        if record_traj:
            pos_np = env.pos.detach().cpu().numpy()
            for m in range(len(scenarios)):
                trajs[m].append(pos_np[m].copy())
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
        "trajectories": trajs,
    }

# ==============================================================================
# Initialize Actor & Critic
# ==============================================================================
print("\n=== Initializing Actor & Critic ===")
actor = SymmetricPopSANActor(
    obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8, substeps=4,
    use_bf16=True,
    env_max_v=0.6, env_max_w=2.0,
).to(device)
actor.init_rl_log_std()

critic = CentralizedCritic(state_dim=64, hidden_dim=256).to(device)
print(f"Actor params: {sum(p.numel() for p in actor.parameters()):,}")
print(f"Critic params: {sum(p.numel() for p in critic.parameters()):,}")

# ==============================================================================
# Load v22 checkpoint to bootstrap training
# ==============================================================================
print("\n=== Loading v22 checkpoint for bootstrapping ===")
idx_entries = load_index("/home/andy/snn_project/weights")
v22_entry = [e for e in idx_entries if e.get("version") == 22]
if v22_entry:
    v22_path = v22_entry[0]["path"]
    print(f"  Found v22: {v22_path} (unseen_deliv_rate={v22_entry[0].get('unseen_deliv_rate', 'N/A'):.4f})")
    ckpt = load_checkpoint(v22_path, device=str(device))
    actor.load_state_dict(ckpt["actor_state_dict"])
    if "critic_state_dict" in ckpt:
        critic.load_state_dict(ckpt["critic_state_dict"])
    print(f"  ✓ Loaded v22 weights into actor & critic")
else:
    print("  v22 not found, starting from random init")

# ==============================================================================
# MAPPO Configuration
# ==============================================================================
mappo_cfg = MAPPOConfig(
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.02,  # higher entropy to maintain exploration during fine-tuning
    actor_lr=1e-4,  # moderate LR to improve v22 without destroying learned behavior
    critic_lr=8e-4,  # original critic LR
    max_grad_norm=0.5,
    chunk_len=24,
    ppo_epochs=3,
    use_bf16=True,
)

actor_opt = torch.optim.Adam(actor.parameters(), lr=mappo_cfg.actor_lr)
critic_opt = torch.optim.Adam(critic.parameters(), lr=mappo_cfg.critic_lr)

# ==============================================================================
# MAPPO Update Function
# ==============================================================================
def mappo_update_symmetric(
    actor: SymmetricPopSANActor,
    critic: CentralizedCritic,
    actor_opt,
    critic_opt,
    rollout: dict,
    cfg: MAPPOConfig,
    rate_reg_coef: float = 0.05,
):
    """Per-timestep CTDE MAPPO update matching notebook layout."""
    obs = rollout["obs"]           # [T, N, 48]  N = B*R
    actions = rollout["actions"]   # [T, N, 2]
    old_log_probs = rollout["old_log_probs"]  # [T, N]
    returns = rollout["returns"]   # [T, N]
    advantages = rollout["advantages"]  # [T, N]
    dones = rollout["dones"]       # [T, N]
    values = rollout["values"]     # [T, N]
    state = rollout["state"]       # [T, N, 64]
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
            # Detach SNN state each chunk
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

                v_pred = critic(state[k]).squeeze(-1)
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
# Curriculum
# ==============================================================================
curriculum = [
    ("stage_2a_mappo", 6, 16, 600, 0.60),
    ("stage_2b_mappo", 6, 16, 600, 0.60),
    ("stage_2c_mappo", 6, 16, 600, 0.60),
]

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

# ==============================================================================
# Training Loop
# ==============================================================================
B_TRAIN = 32  # Reduced from 64 to fit in ~16GB VRAM
MIN_DELIV_GATE = 0.60

history = {
    "update": [],
    "stage": [],
    "mean_reward": [],
    "policy_loss": [],
    "value_loss": [],
    "val_updates": [],
    "val_deliv_rate": [],
    "val_collisions": [],
    "val_score": [],
}

best_val_score = -1e9
global_upd = 0

print("\n" + "=" * 70)
print("STARTING MAPPO TRAINING")
print("=" * 70)

for stage_idx, (stage_name, n_rob, max_upds, rollout_T, advance_gate) in enumerate(curriculum):
    print(f"\n{'='*70}")
    print(f"=== Starting Stage {stage_name} (robots={n_rob}, max_updates={max_upds}, B={B_TRAIN}, T={rollout_T}, gate>{advance_gate:.2f}) ===")
    print(f"{'='*70}")

    sc_list = make_stage_scenarios(stage_name, base_seed=1000 + stage_idx * 1000, num_envs=B_TRAIN)
    base_env = GPUWarehouseEnvOptionB(
        batch_size=B_TRAIN, scenarios=sc_list, num_robots=n_rob, max_time=120.0, device=str(device)
    )
    env = FixedOptionBEnvWrapper(
        base_env,
        dist_shaping_coef=0.6,
        pickup_bonus=2.0,
        delivery_bonus=10.0,
        omega_penalty_coef=0.002,
        enable_shaping=True,  # match notebook — shaping with original params is stable
        collision_penalty_scale=1.0,
    )
    local_obs, global_state = env.reset()
    actor_state = actor.init_state(B_TRAIN * n_rob, device=device)

    stage_best_deliv = 0.0
    no_improve_count = 0  # early stopping: collapse detection

    for u in range(max_upds):
        global_upd += 1
        obs_buf, st_buf, act_buf, lp_buf, rew_buf, done_buf, val_buf = [], [], [], [], [], [], []

        actor.eval()
        critic.eval()

        # Signal wrapper to reset per-rollout step counter for warmup
        env.begin_rollout()

        with torch.no_grad():
            for t in range(rollout_T):
                # Per-robot flattening to match notebook layout
                obs_flat = local_obs.view(-1, 48)  # [B*R, 48]
                st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN * n_rob, 64)  # [B*R, 64]

                act_norm, lp, actor_state = actor.act_norm(obs_flat, actor_state, deterministic=False)
                val = critic(st_flat).squeeze(-1)  # [B*R]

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

            # Last value bootstrap (per-robot)
            next_st_flat = global_state.unsqueeze(1).expand(B_TRAIN, n_rob, 64).reshape(B_TRAIN * n_rob, 64)
            next_val = critic(next_st_flat).squeeze(-1)

        # Compute returns and advantages (per-robot view: [T, B*R])
        rewards = torch.stack(rew_buf, dim=0)
        dones = torch.stack(done_buf, dim=0)
        values = torch.stack(val_buf, dim=0)
        T_actual = len(rew_buf)
        B_R = B_TRAIN * n_rob

        advantages = torch.zeros(T_actual, B_R, device=device)
        returns = torch.zeros(T_actual, B_R, device=device)
        gae = torch.zeros(B_R, device=device)

        for t in reversed(range(T_actual)):
            # Use next_val bootstrap for the last timestep
            next_v = next_val if t == T_actual - 1 else values[t + 1]
            not_done = 1.0 - dones[t].float()
            delta = rewards[t] + mappo_cfg.gamma * not_done * next_v - values[t]
            gae = delta + mappo_cfg.gamma * mappo_cfg.gae_lambda * not_done * gae
            advantages[t] = gae
            returns[t] = gae + values[t]

        # Normalize advantages for stability (matching notebook)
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

        stats = mappo_update_symmetric(actor, critic, actor_opt, critic_opt, rollout, mappo_cfg, rate_reg_coef=0.05)
        mean_rew = float(rollout["rewards"].sum(dim=0).mean().item())

        history["update"].append(global_upd)
        history["stage"].append(stage_name)
        history["mean_reward"].append(mean_rew)
        history["policy_loss"].append(stats["policy_loss"])
        history["value_loss"].append(stats["value_loss"])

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

            # Save checkpoint
            if val_res["deliv_rate"] > stage_best_deliv:
                stage_best_deliv = val_res["deliv_rate"]
                ckpt_path = save_option_b_checkpoint(
                    actor, critic, mappo_cfg, stage_name,
                    val_res["val_score"], val_res["deliv_rate"],
                    int(val_res["mean_collisions"] * len(UNSEEN_VAL_SCENARIOS)),
                    weights_dir="/home/andy/snn_project/weights"
                )
                print(f"    [SAVE] checkpoint v{ckpt_path['version']}: {ckpt_path['path']} (deliv={val_res['deliv_rate']:.4f})")

            # Check advance gate
            if val_res["deliv_rate"] >= advance_gate and u < max_upds - 1:
                print(f"    [GATE PASSED] deliv_rate={val_res['deliv_rate']:.4f} >= {advance_gate:.2f}")
                break

            # Early stopping: if best hasn't improved in 15 evaluations, stop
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

# Load best checkpoint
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

# Compare vs greedy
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
