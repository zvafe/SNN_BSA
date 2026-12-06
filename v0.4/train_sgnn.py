"""Two-stage training pipeline for v0.4 snnTorch SGNN Orchestrator.

Stage 1: Multi-epoch Behavior Cloning (BC) warm-start from HungarianTeacherOrchestrator
Stage 2: Stabilized MAPPO fine-tuning with idle-only + NO_OP-masked decoding,
         truncated BPTT, homeostasis loss, KL early stopping, and validation-gated
         checkpointing.
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_orchestrator import (
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
    build_hetero_graph,
)
from sim.teacher_ortools import HungarianTeacherOrchestrator, build_task_waypoints


def evaluate_val(
    model: SGNNOrchestratorNet,
    device: torch.device,
    num_robots: int = 4,
    seeds: Tuple[int, ...] = (9101, 9102, 9103),
) -> Tuple[float, float]:
    """Deterministic validation across held-out seeds. Returns (avg_rate, avg_time)."""
    was_training = model.training
    model.eval()
    policy = SGNNOrchestratorPolicy(model=model, device=device, deterministic=True)
    sim = DotWarehouseSim(num_robots=num_robots, max_time=120.0, coarseness=0.3)

    rates: List[float] = []
    times: List[float] = []
    for seed in seeds:
        sim.reset(seed=seed, num_batches=3, min_items_per_batch=2, max_items_per_batch=3)
        policy.reset()
        for step_idx in range(1200):
            if step_idx % 5 == 0:
                policy.step_orchestrate(sim)
            info = sim.step(dt=0.1)
            if info.done:
                break
        m = sim.get_metrics()
        rates.append(m.delivery_rate)
        times.append(m.sim_time)

    if was_training:
        model.train()
    return sum(rates) / len(rates), sum(times) / len(times)


def train_bc_stage(
    model: SGNNOrchestratorNet,
    device: torch.device,
    episodes: int = 25,
    epochs: int = 4,
    num_robots: int = 4,
    orchestrate_every: int = 5,
    chunk_len: int = 8,
    lr: float = 5e-4,
    homeo_coef: float = 0.5,
    save_path: str = "weights/sgnn_best.pt",
) -> float:
    """Stage 1: Collect teacher trajectories and train for multiple BC epochs."""
    teacher = HungarianTeacherOrchestrator()
    sim = DotWarehouseSim(num_robots=num_robots, max_time=120.0, coarseness=0.3)

    # Collect teacher episodes (only ticks where at least one idle robot gets assigned)
    dataset: List[List[Tuple[object, torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    for ep in range(1, episodes + 1):
        sim.reset(seed=1000 + ep, num_batches=3, min_items_per_batch=2, max_items_per_batch=3)
        ep_samples = []
        for step_idx in range(1200):
            if step_idx % orchestrate_every == 0:
                data, meta = build_hetero_graph(sim, device=device)
                if len(meta.candidate_items) > 0:
                    states = sim.interpreter.get_states()
                    idle_mask = torch.tensor(
                        [
                            (states[rid].carrying is None and states[rid].queue_len == 0)
                            for rid in meta.robot_ids
                        ],
                        dtype=torch.bool,
                        device=device,
                    )
                    if idle_mask.any():
                        assignments = teacher.compute_assignment(sim)
                        uid_to_tidx = {
                            it.item_uid: idx for idx, it in enumerate(meta.candidate_items)
                        }
                        n_t = len(meta.candidate_items)
                        targets = torch.full(
                            (len(meta.robot_ids),), n_t, dtype=torch.long, device=device
                        )
                        valid_rows = torch.zeros(len(meta.robot_ids), dtype=torch.bool, device=device)
                        for r_idx, rid in enumerate(meta.robot_ids):
                            if idle_mask[r_idx] and rid in assignments:
                                item, _, _ = assignments[rid]
                                if item.item_uid in uid_to_tidx and item.status == "PENDING":
                                    targets[r_idx] = uid_to_tidx[item.item_uid]
                                    valid_rows[r_idx] = True

                        if valid_rows.any():
                            avail_mask = torch.tensor(
                                [it.status == "PENDING" for it in meta.candidate_items],
                                dtype=torch.bool,
                                device=device,
                            )
                            ep_samples.append((data, targets, valid_rows, avail_mask))

                teacher.step_orchestrate(sim)

            info = sim.step(dt=0.1)
            if info.done:
                break
        if ep_samples:
            dataset.append(ep_samples)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val_rate = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_steps = 0
        for ep_samples in dataset:
            model.reset_membrane()
            chunk_loss = torch.tensor(0.0, device=device)
            chunk_steps = 0

            for data, targets, valid_rows, avail_mask in ep_samples:
                assign_logits, wp_offsets, _, homeo_loss = model(data)
                n_t = avail_mask.size(0)
                # Mask non-pending tasks and NO_OP during BC supervision
                masked_logits = assign_logits.clone()
                masked_logits[:, :n_t][:, ~avail_mask] = -1e9
                masked_logits[:, n_t] = -1e9

                ce_loss = F.cross_entropy(masked_logits[valid_rows], targets[valid_rows])
                offset_reg = 0.05 * wp_offsets.pow(2).mean()
                step_loss = ce_loss + offset_reg + homeo_coef * homeo_loss

                chunk_loss = chunk_loss + step_loss
                chunk_steps += 1
                total_steps += 1

                if chunk_steps >= chunk_len:
                    optimizer.zero_grad()
                    (chunk_loss / chunk_steps).backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()
                    model.detach_membrane()
                    total_loss += float(chunk_loss.item())
                    chunk_loss = torch.tensor(0.0, device=device)
                    chunk_steps = 0

            if chunk_steps > 0:
                optimizer.zero_grad()
                (chunk_loss / chunk_steps).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                model.detach_membrane()
                total_loss += float(chunk_loss.item())

        val_rate, val_time = evaluate_val(model, device, num_robots=num_robots)
        if val_rate >= best_val_rate:
            best_val_rate = val_rate
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)
        print(
            f"[BC Epoch {epoch:02d}/{epochs}] loss={total_loss / max(1, total_steps):.4f} "
            f"val_rate={val_rate:.3f} val_time={val_time:.1f}s"
        )

    return best_val_rate


def _masked_logits(
    assign_logits: torch.Tensor,
    avail_mask: torch.Tensor,
) -> torch.Tensor:
    """Mask unavailable tasks and NO_OP when pending tasks exist."""
    n_t = avail_mask.size(0)
    out = assign_logits.clone()
    if avail_mask.any():
        out[:, :n_t][:, ~avail_mask] = -1e9
        out[:, n_t] = -1e9
    return out


def train_mappo_stage(
    model: SGNNOrchestratorNet,
    device: torch.device,
    updates: int = 25,
    num_robots: int = 4,
    orchestrate_every: int = 5,
    lr: float = 5e-5,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_eps: float = 0.2,
    homeo_coef: float = 0.5,
    ent_coef: float = 0.005,
    target_kl: float = 0.03,
    best_val_rate: float = -1.0,
    save_path: str = "weights/sgnn_best.pt",
) -> None:
    """Stage 2: Stabilized MAPPO fine-tuning with validation-gated checkpointing."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, updates), eta_min=1e-5
    )
    sim = DotWarehouseSim(num_robots=num_robots, max_time=120.0, coarseness=0.3)

    for upd in range(1, updates + 1):
        sim.reset(seed=2000 + upd, num_batches=3, min_items_per_batch=2, max_items_per_batch=3)
        model.reset_membrane()
        model.eval()

        traj = []
        for step_idx in range(1200):
            if step_idx % orchestrate_every == 0:
                data, meta = build_hetero_graph(sim, device=device)
                if len(meta.candidate_items) > 0:
                    states = sim.interpreter.get_states()
                    idle_mask = torch.tensor(
                        [
                            (states[rid].carrying is None and states[rid].queue_len == 0)
                            for rid in meta.robot_ids
                        ],
                        dtype=torch.bool,
                        device=device,
                    )
                    avail_mask = torch.tensor(
                        [it.status == "PENDING" for it in meta.candidate_items],
                        dtype=torch.bool,
                        device=device,
                    )

                    if idle_mask.any() and avail_mask.any():
                        with torch.no_grad():
                            assign_logits, _, value, _ = model(data)
                            n_t = len(meta.candidate_items)
                            m_logits = _masked_logits(assign_logits, avail_mask)
                            dist = torch.distributions.Categorical(logits=m_logits)
                            actions = dist.sample()
                            old_logprob = dist.log_prob(actions)[idle_mask].sum()

                        # Conflict-free execution for idle robots
                        taken = set()
                        for r_idx, rid in enumerate(meta.robot_ids):
                            if not idle_mask[r_idx]:
                                continue
                            t_idx = int(actions[r_idx].item())
                            if t_idx < n_t and t_idx not in taken and avail_mask[t_idx]:
                                taken.add(t_idx)
                                item = meta.candidate_items[t_idx]
                                bay_id = meta.candidate_bays[t_idx]
                                st = states[rid]
                                cmds = build_task_waypoints(sim, rid, (st.x, st.y), bay_id, item)
                                sim.assign_task_and_waypoints(rid, item.item_uid, bay_id, cmds)

                        tick_reward = 0.0
                        done = False
                        for _ in range(orchestrate_every):
                            info = sim.step(dt=0.1)
                            tick_reward += 2.0 * info.delivered_this_step
                            tick_reward -= 0.05 * info.collisions_this_step
                            tick_reward -= 0.01
                            if info.done:
                                done = True
                                break

                        traj.append({
                            "data": data,
                            "idle_mask": idle_mask,
                            "avail_mask": avail_mask,
                            "actions": actions,
                            "old_logprob": old_logprob.detach(),
                            "value": value.squeeze().detach(),
                            "reward": tick_reward,
                            "done": done,
                        })
                        if done:
                            break
                        continue

            info = sim.step(dt=0.1)
            if info.done:
                break

        if not traj:
            continue

        T = len(traj)
        advantages = torch.zeros(T, device=device)
        returns = torch.zeros(T, device=device)
        gae = 0.0
        next_val = 0.0
        for t in reversed(range(T)):
            mask = 0.0 if traj[t]["done"] else 1.0
            delta = traj[t]["reward"] + gamma * next_val * mask - traj[t]["value"]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae
            returns[t] = gae + traj[t]["value"]
            next_val = traj[t]["value"]

        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

        model.train()
        for _ in range(3):
            model.reset_membrane()
            total_loss = torch.tensor(0.0, device=device)
            kl_sum = 0.0
            for t, step in enumerate(traj):
                assign_logits, _, value, homeo_loss = model(step["data"])
                m_logits = _masked_logits(assign_logits, step["avail_mask"])
                dist = torch.distributions.Categorical(logits=m_logits)
                idle = step["idle_mask"]
                new_logprob = dist.log_prob(step["actions"])[idle].sum()
                entropy = dist.entropy()[idle].mean()

                log_ratio = new_logprob - step["old_logprob"]
                ratio = torch.exp(torch.clamp(log_ratio, -5.0, 5.0))
                kl_sum += float((ratio - 1.0 - log_ratio).abs().item())

                adv = advantages[t]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                policy_loss = -torch.min(surr1, surr2)
                value_loss = F.mse_loss(value.squeeze(), returns[t])

                total_loss = (
                    total_loss
                    + policy_loss
                    + 0.5 * value_loss
                    - ent_coef * entropy
                    + homeo_coef * homeo_loss
                )

                if (t + 1) % 8 == 0:
                    model.detach_membrane()

            optimizer.zero_grad()
            (total_loss / T).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()

            if (kl_sum / T) > target_kl:
                break

        scheduler.step()
        if upd % 5 == 0 or upd == updates:
            val_rate, val_time = evaluate_val(model, device, num_robots=num_robots)
            if val_rate >= best_val_rate:
                best_val_rate = val_rate
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)
            m = sim.get_metrics()
            print(
                f"[MAPPO Upd {upd:02d}/{updates}] train_rate={m.delivery_rate:.3f} "
                f"val_rate={val_rate:.3f} val_time={val_time:.1f}s best_val={best_val_rate:.3f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train v0.4 snnTorch SGNN Orchestrator")
    parser.add_argument("--bc-episodes", type=int, default=25)
    parser.add_argument("--bc-epochs", type=int, default=4)
    parser.add_argument("--mappo-updates", type=int, default=25)
    parser.add_argument("--num-robots", type=int, default=4)
    parser.add_argument("--save-path", type=str, default="weights/sgnn_best.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SGNN on device: {device}")
    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4, horizon_steps=3).to(device)

    best_val = train_bc_stage(
        model,
        device,
        episodes=args.bc_episodes,
        epochs=args.bc_epochs,
        num_robots=args.num_robots,
        save_path=args.save_path,
    )
    # Reload best BC checkpoint before MAPPO
    model.load_state_dict(torch.load(args.save_path, map_location=device))
    train_mappo_stage(
        model,
        device,
        updates=args.mappo_updates,
        num_robots=args.num_robots,
        best_val_rate=best_val,
        save_path=args.save_path,
    )
    print(f"Finished training. Best validation checkpoint saved to {args.save_path}")


if __name__ == "__main__":
    main()
