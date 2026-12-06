"""Tests for v0.5 Live CT-SGNN Inspector (SGNNProbe, DecisionSnapshot, weight stats)."""

from __future__ import annotations

import math

import torch

from sim.dot_sim import DotWarehouseSim
from sim.sgnn_inspector import (
    EDGE_FEATURE_NAMES,
    LIF_MODULE_NAMES,
    MEMBRANE_NAMES,
    DecisionSnapshot,
    SGNNProbe,
)
from sim.sgnn_orchestrator import (
    DenseGNNOrchestratorNet,
    SGNNOrchestratorNet,
    SGNNOrchestratorPolicy,
)


def test_sgnn_probe_captures_spikes_membranes_and_history() -> None:
    device = torch.device("cpu")
    sim = DotWarehouseSim(num_robots=4, max_time=120.0)
    sim.reset(seed=201, num_batches=3, min_items_per_batch=2, max_items_per_batch=3)

    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4, tau_mem=5.0).to(device)
    model.eval()
    policy = SGNNOrchestratorPolicy(model=model, device=device, deterministic=True)
    policy.reset()

    probe = SGNNProbe(model=model, maxlen=50)
    snapshots = []
    dt_k = 0.5
    for step_idx in range(15):
        if step_idx % 5 == 0:
            snap = probe.step_and_capture(policy, sim, dt_k=dt_k)
            if snap is not None:
                snapshots.append(snap)
        sim.step(dt=0.1)

    assert len(snapshots) >= 2
    assert len(probe.history) == len(snapshots)

    for idx, snap in enumerate(snapshots):
        assert isinstance(snap, DecisionSnapshot)
        assert snap.epoch_idx == idx
        assert math.isclose(snap.decay_factor, math.exp(-dt_k / 5.0), rel_tol=1e-6)

        n_r = len(snap.robot_ids)
        n_t = len(snap.task_uids)
        assert n_r == 4
        assert n_t >= 1

        # All 8 LIF modules captured with shape [4, N_nodes, 64]
        for lif_name in LIF_MODULE_NAMES:
            assert lif_name in snap.spikes
            spk = snap.spikes[lif_name]
            assert spk.device.type == "cpu"
            assert spk.ndim == 3
            assert spk.shape[0] == 4
            assert spk.shape[2] == 64

        assert snap.spikes["lif2_robot"].shape == (4, n_r, 64)
        assert snap.spikes["lif2_task"].shape == (4, n_t, 64)

        # All 4 persistent membranes captured pre and post
        for mem_name in MEMBRANE_NAMES:
            assert mem_name in snap.pre_mem
            assert mem_name in snap.post_mem
            assert snap.pre_mem[mem_name].device.type == "cpu"
            assert snap.post_mem[mem_name].device.type == "cpu"

        assert snap.assign_logits.shape == (n_r, n_t + 1)
        assert snap.assign_probs.shape == (n_r, n_t + 1)
        assert torch.allclose(snap.assign_probs.sum(dim=-1), torch.ones(n_r), atol=1e-5)
        assert snap.edge_attr.shape == (n_r, n_t, 5)
        assert sorted(snap.decode_order) == list(range(n_r))

    # On epoch 0 pre_mem is zero, on epoch 1 pre_mem equals epoch 0 post_mem
    assert torch.allclose(snapshots[0].pre_mem["mem1_robot"], torch.zeros(4, 64))
    assert torch.allclose(snapshots[1].pre_mem["mem1_robot"], snapshots[0].post_mem["mem1_robot"])

    probe.reset()
    assert len(probe.history) == 0


def test_sgnn_probe_graceful_with_dense_gnn() -> None:
    device = torch.device("cpu")
    sim = DotWarehouseSim(num_robots=4, max_time=120.0)
    sim.reset(seed=202, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)

    dense = DenseGNNOrchestratorNet(hidden_dim=64).to(device)
    dense.eval()
    policy = SGNNOrchestratorPolicy(model=dense, device=device, deterministic=True)
    policy.reset()

    probe = SGNNProbe(model=dense)
    snap = probe.step_and_capture(policy, sim, dt_k=0.5)
    assert snap is not None
    assert snap.spikes == {}
    assert snap.pre_mem == {}
    assert snap.post_mem == {}
    n_r = len(snap.robot_ids)
    n_t = len(snap.task_uids)
    assert snap.assign_probs.shape == (n_r, n_t + 1)
    assert snap.edge_attr.shape == (n_r, n_t, 5)


def test_extract_weight_stats_slices_133_features() -> None:
    model = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4)
    # Set deterministic distinct values per slice to verify exact slicing
    with torch.no_grad():
        w = model.pointer_mlp[0].weight
        w.zero_()
        w[:, 0:64] = 1.0
        w[:, 64:128] = 2.0
        for idx in range(5):
            w[:, 128 + idx] = float(idx + 3)

    stats = SGNNProbe.extract_weight_stats(model)
    blocks = stats["pointer_blocks"]

    assert blocks["robot_rate"]["slice"] == (0, 64)
    assert blocks["robot_rate"]["num_cols"] == 64
    assert math.isclose(blocks["robot_rate"]["mean_abs"], 1.0, rel_tol=1e-6)

    assert blocks["task_rate"]["slice"] == (64, 128)
    assert blocks["task_rate"]["num_cols"] == 64
    assert math.isclose(blocks["task_rate"]["mean_abs"], 2.0, rel_tol=1e-6)

    for idx, feat_name in enumerate(EDGE_FEATURE_NAMES):
        assert blocks[feat_name]["slice"] == (128 + idx, 129 + idx)
        assert blocks[feat_name]["num_cols"] == 1
        assert math.isclose(blocks[feat_name]["mean_abs"], float(idx + 3), rel_tol=1e-6)

    assert "conv1" in stats["conv_layers"]
    assert "conv2" in stats["conv_layers"]
    assert stats["conv_layers"]["conv1"]["num_params"] > 0
    assert len(stats["conv_layers"]["conv1"]["hist_counts"]) == 16


def test_diagram_snapshot_fields_spiking_and_dense() -> None:
    from sim.sgnn_inspector import SGNNInspectorPanel

    device = torch.device("cpu")
    sim = DotWarehouseSim(num_robots=4, max_time=120.0)
    sim.reset(seed=203, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)

    # 1. Spiking SGNNOrchestratorNet
    sgnn = SGNNOrchestratorNet(hidden_dim=64, num_substeps=4).to(device)
    sgnn.eval()
    policy = SGNNOrchestratorPolicy(model=sgnn, device=device, deterministic=True)
    policy.reset()
    probe = SGNNProbe(model=sgnn)

    snap = probe.step_and_capture(policy, sim, dt_k=0.5)
    assert snap is not None
    assert snap.is_spiking is True
    n_r = len(snap.robot_ids)
    n_t = len(snap.task_uids)
    for lif_name in LIF_MODULE_NAMES:
        assert lif_name in snap.lif_mem
        assert snap.lif_mem[lif_name].shape[0] == 4
        assert snap.lif_mem[lif_name].shape[2] == 64
    assert set(snap.enc_norms.keys()) == {"robot", "task", "station", "roadmap"}
    assert snap.enc_norms["robot"].shape == (n_r,)
    assert snap.enc_norms["task"].shape == (n_t,)
    assert len(snap.station_ids) == 2
    assert len(snap.station_queue_counts) == 2
    assert len(snap.robot_states_info) == n_r
    assert len(snap.task_meta_info) == n_t
    assert snap.roadmap_count > 0

    statuses = SGNNInspectorPanel._compute_decoder_statuses(snap)
    assert len(statuses) == n_r * n_t
    for r_idx, t_idx in snap.chosen.items():
        assert statuses[(r_idx, t_idx)] == "CHOSEN"

    # 2. DenseGNNOrchestratorNet graceful degradation
    sim.reset(seed=203, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)
    dense = DenseGNNOrchestratorNet(hidden_dim=64).to(device)
    dense.eval()
    dense_policy = SGNNOrchestratorPolicy(model=dense, device=device, deterministic=True)
    dense_policy.reset()
    dense_probe = SGNNProbe(model=dense)

    dsnap = dense_probe.step_and_capture(dense_policy, sim, dt_k=0.5)
    assert dsnap is not None
    assert dsnap.is_spiking is False
    assert dsnap.lif_mem == {}
    assert dsnap.spikes == {}
    assert "layer1_robot" in dsnap.dense_acts
    assert "layer2_task" in dsnap.dense_acts
    assert set(dsnap.enc_norms.keys()) == {"robot", "task", "station", "roadmap"}

