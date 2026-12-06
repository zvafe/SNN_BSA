"""Tests for v0.5 CT-SGNN Orchestrator, DenseGNN ablation, Critic, and Decoder."""

import torch

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    NonSpikingCriticNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
    build_hetero_graph,
    decode_assignments,
)


def test_sgnn_forward_and_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DotWarehouseSim(num_robots=6, max_time=120.0)
    sim.reset(seed=101, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)

    data, meta = build_hetero_graph(sim, dt_k=0.5, device=device)
    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
    model.reset_membrane()

    assign_logits, homeo_loss, mean_rate = model(data, dt_k=0.5)

    n_r = len(meta.robot_ids)
    n_t = len(meta.candidate_items)
    assert assign_logits.shape == (n_r, n_t + 1)
    assert data["robot", "to_task", "task"].edge_attr.shape == (n_r * max(1, n_t), 5)
    assert torch.isfinite(homeo_loss)
    assert torch.isfinite(mean_rate)

    # Persistent membranes ONLY on fixed nodes (robot & station)
    assert model.mem1_robot is not None and model.mem1_robot.shape == (n_r, 64)
    assert model.mem1_station is not None and model.mem1_station.shape == (2, 64)

    loss = assign_logits.sum() + homeo_loss
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)


def test_dense_gnn_and_critic_forward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DotWarehouseSim(num_robots=6, max_time=120.0)
    sim.reset(seed=102, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)

    data, meta = build_hetero_graph(sim, dt_k=0.5, device=device)
    dense = DenseGNNOrchestratorNet(hidden_dim=64).to(device)
    critic = NonSpikingCriticNet(hidden_dim=64).to(device)

    logits, homeo, rate = dense(data, dt_k=0.5)
    val = critic(data)

    n_r = len(meta.robot_ids)
    n_t = len(meta.candidate_items)
    assert logits.shape == (n_r, n_t + 1)
    assert val.shape == (1,)
    assert torch.isfinite(val).all()

    chosen, lp, ent = decode_assignments(logits, meta.idle_mask, meta.avail_mask, deterministic=False)
    assert len(chosen) <= min(n_r, n_t)
    assert len(set(chosen.values())) == len(chosen)  # conflict-free
    assert torch.isfinite(lp) and torch.isfinite(ent)


def test_sgnn_policy_step_orchestrate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DotWarehouseSim(num_robots=6, max_time=60.0)
    sim.reset(seed=103, num_batches=1, min_items_per_batch=3, max_items_per_batch=3)

    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
    policy = SGNNOrchestratorPolicy(model=model, device=device, deterministic=True)
    policy.reset()

    policy.step_orchestrate(sim, dt_k=0.1)
    info = sim.step(dt=0.1)
    assert sim.sim_time > 0.0
    assert info.sim_time > 0.0
