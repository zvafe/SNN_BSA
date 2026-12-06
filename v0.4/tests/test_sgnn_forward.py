"""Tests for snnTorch SGNNOrchestratorNet and SGNNOrchestratorPolicy."""

import torch

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_orchestrator import (
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
    build_hetero_graph,
)


def test_sgnn_forward_and_backward():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DotWarehouseSim(num_robots=4, max_time=60.0)
    sim.reset(seed=101, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)

    data, meta = build_hetero_graph(sim, device=device)
    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4, horizon_steps=3).to(device)
    model.reset_membrane()

    assign_logits, wp_offsets, value, homeo_loss = model(data)

    n_r = len(meta.robot_ids)
    n_t = len(meta.candidate_items)
    assert assign_logits.shape == (n_r, n_t + 1)
    assert wp_offsets.shape == (n_r, n_t, 3, 2)
    assert value.shape == (1,)
    assert torch.isfinite(homeo_loss)

    loss = assign_logits.sum() + wp_offsets.pow(2).mean() + value.squeeze() + homeo_loss
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)


def test_sgnn_policy_step_orchestrate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim = DotWarehouseSim(num_robots=4, max_time=30.0, coarseness=0.3)
    sim.reset(seed=102, num_batches=1, min_items_per_batch=3, max_items_per_batch=3)

    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4, horizon_steps=3).to(device)
    policy = SGNNOrchestratorPolicy(model=model, device=device, deterministic=True)
    policy.reset()

    for step_idx in range(30):
        if step_idx % 5 == 0:
            policy.step_orchestrate(sim)
        info = sim.step(dt=0.1)
        if info.done:
            break

    assert sim.sim_time > 0.0
