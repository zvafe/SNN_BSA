"""Unit tests for PopSANActor, CentralizedCritic, BCTrainer, MAPPOTrainer, and weights_manager."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import torch

from sim.snn_mappo import (
    ATanSurrogate,
    BCTrainer,
    CentralizedCritic,
    FastSigmoidSurrogate,
    MAPPOConfig,
    MAPPOTrainer,
    PopSANActor,
)
from sim.weights_manager import (
    get_latest_option_b,
    load_checkpoint,
    load_index,
    migrate_legacy_option_a,
    save_option_b_checkpoint,
)


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_surrogate_gradient_flow_all_layers() -> None:
    torch.manual_seed(0)
    x = torch.linspace(-1.0, 1.0, 16, requires_grad=True)
    y_atan = ATanSurrogate.apply(x, 2.0)
    y_atan.sum().backward()
    assert x.grad is not None and torch.all(x.grad > 0)

    x2 = torch.linspace(-1.0, 1.0, 16, requires_grad=True)
    y_fs = FastSigmoidSurrogate.apply(x2, 10.0)
    y_fs.sum().backward()
    assert x2.grad is not None and torch.all(x2.grad > 0)

    actor = PopSANActor(obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8, substeps=4, use_bf16=False).to(DEVICE)
    obs = torch.randn(6, 48, device=DEVICE) * 0.5
    act = torch.zeros(6, 2, device=DEVICE)
    state = actor.init_state(6, device=DEVICE)

    log_probs, entropy, _ = actor.evaluate_sequence(obs.unsqueeze(0), act.unsqueeze(0), state)
    loss = -(log_probs.mean() + 0.01 * entropy.mean())
    loss.backward()

    checked_params = [
        ("fc_in.weight", actor.fc_in.weight),
        ("lif1.beta_raw", actor.lif1.beta_raw),
        ("rec_lif2.fc_in.weight", actor.rec_lif2.fc_in.weight),
        ("rec_lif2.fc_rec.weight", actor.rec_lif2.fc_rec.weight),
        ("rec_lif2.beta_raw", actor.rec_lif2.beta_raw),
        ("fc_out.weight", actor.fc_out.weight),
        ("log_std", actor.log_std),
    ]
    for name, param in checked_params:
        assert param.grad is not None, f"Missing gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


def test_membrane_state_reset_on_done() -> None:
    torch.manual_seed(42)
    actor = PopSANActor(obs_dim=48, hidden_dim=128, substeps=4, use_bf16=False).to(DEVICE)
    actor.eval()

    obs_t0 = torch.randn(2, 48, device=DEVICE)
    obs_t1 = torch.randn(2, 48, device=DEVICE)
    act_seq = torch.zeros(2, 2, 2, device=DEVICE)
    done_seq = torch.tensor([[1.0, 0.0], [0.0, 0.0]], device=DEVICE)

    init_state = actor.init_state(2, device=DEVICE)
    lp_reset, _, _ = actor.evaluate_sequence(
        torch.stack([obs_t0, obs_t1], dim=0),
        act_seq,
        init_state,
        done_seq=done_seq,
    )

    # Batch 0 was reset after t=0, so its t=1 output must match a fresh single-step from zero state
    fresh_state = actor.init_state(1, device=DEVICE)
    lp_fresh, _, _ = actor.evaluate_sequence(
        obs_t1[0:1].unsqueeze(0),
        act_seq[1:2, 0:1],
        fresh_state,
    )
    assert torch.allclose(lp_reset[1, 0], lp_fresh[0, 0], atol=1e-5)


def test_centralized_critic_shape_and_float32() -> None:
    critic = CentralizedCritic(state_dim=64, hidden_dim=256).to(DEVICE)
    state_bf16 = torch.randn(8, 64, device=DEVICE, dtype=torch.bfloat16) if DEVICE == "cuda" else torch.randn(8, 64)
    val = critic(state_bf16)
    assert val.shape == (8, 1)
    assert val.dtype == torch.float32


def test_bc_trainer_reduces_mse_loss() -> None:
    torch.manual_seed(7)
    obs_seqs, act_seqs = BCTrainer.collect_greedy_expert_data(seeds=(1,), max_steps=16)
    assert obs_seqs.shape == (16, 6, 48)
    assert act_seqs.shape == (16, 6, 2)

    actor = PopSANActor(obs_dim=48, hidden_dim=128, substeps=4, use_bf16=(DEVICE == "cuda")).to(DEVICE)
    metrics = BCTrainer.train_bc(
        actor,
        obs_seqs,
        act_seqs,
        epochs=15,
        lr=3e-3,
        chunk_len=8,
        device=DEVICE,
    )
    assert metrics["final_loss"] < metrics["initial_loss"]


def test_mappo_rollout_and_bptt_update_no_nans() -> None:
    torch.manual_seed(11)
    B, T = 4, 32
    actor = PopSANActor(obs_dim=48, hidden_dim=128, substeps=4, use_bf16=(DEVICE == "cuda")).to(DEVICE)
    critic = CentralizedCritic(state_dim=64, hidden_dim=256).to(DEVICE)
    trainer = MAPPOTrainer(actor, critic, config=MAPPOConfig(chunk_len=16, ppo_epochs=2), device=DEVICE)

    state_tuple = actor.init_state(B, device=DEVICE)
    obs_list, state_list, act_list, lp_list, rew_list, done_list, val_list = [], [], [], [], [], [], []

    for t in range(T):
        obs_t = torch.randn(B, 48, device=DEVICE) * 0.5
        g_state_t = torch.randn(B, 64, device=DEVICE) * 0.5
        with torch.no_grad():
            action_t, log_prob_t, state_tuple = actor.act(obs_t, state_tuple)
            value_t = critic(g_state_t).squeeze(-1)
        done_t = torch.zeros(B, device=DEVICE)
        if t == 15:
            done_t[0] = 1.0
            state_tuple = actor.reset_state_on_done(state_tuple, done_t)

        obs_list.append(obs_t)
        state_list.append(g_state_t)
        act_list.append(action_t)
        lp_list.append(log_prob_t)
        rew_list.append(torch.randn(B, device=DEVICE) * 0.1)
        done_list.append(done_t)
        val_list.append(value_t)

    with torch.no_grad():
        next_value = critic(torch.randn(B, 64, device=DEVICE)).squeeze(-1)

    rollout = {
        "obs": torch.stack(obs_list, dim=0),
        "state": torch.stack(state_list, dim=0),
        "actions": torch.stack(act_list, dim=0),
        "old_log_probs": torch.stack(lp_list, dim=0),
        "rewards": torch.stack(rew_list, dim=0),
        "dones": torch.stack(done_list, dim=0),
        "values": torch.stack(val_list, dim=0),
        "next_value": next_value,
    }
    stats = trainer.update(rollout)
    for key in ("policy_loss", "value_loss", "entropy"):
        assert torch.isfinite(torch.tensor(stats[key])), f"Non-finite {key}: {stats[key]}"


def test_weights_manager_migration_and_option_b(tmp_path: Path) -> None:
    src_weights = Path("best_snn_weights.pt")
    assert src_weights.exists(), "Expected best_snn_weights.pt in project root"

    tmp_src = tmp_path / "best_snn_weights.pt"
    shutil.copy2(src_weights, tmp_src)
    wdir = tmp_path / "weights"

    leg_entry = migrate_legacy_option_a(src_path=tmp_src, weights_dir=wdir)
    assert leg_entry is not None
    assert tmp_src.exists(), "Legacy source file must NOT be deleted"
    assert Path(leg_entry["path"]).exists()
    assert leg_entry["version"] == 0
    assert leg_entry["stage"] == "option_a_legacy"

    # Idempotent re-migration
    leg_entry_2 = migrate_legacy_option_a(src_path=tmp_src, weights_dir=wdir)
    assert leg_entry_2 == leg_entry

    actor = PopSANActor(obs_dim=48, hidden_dim=128)
    critic = CentralizedCritic(state_dim=64, hidden_dim=256)
    cfg = MAPPOConfig()

    e1 = save_option_b_checkpoint(
        actor, critic, cfg, stage="bc", fitness=0.45, unseen_deliv_rate=0.5, unseen_collisions=2, notes="bc", weights_dir=wdir
    )
    e2 = save_option_b_checkpoint(
        actor, critic, cfg, stage="mappo", fitness=0.85, unseen_deliv_rate=0.9, unseen_collisions=0, notes="mappo", weights_dir=wdir
    )
    assert e1["version"] == 1
    assert e2["version"] == 2

    index = load_index(wdir)
    assert len(index) == 3
    required_keys = {"version", "timestamp", "stage", "fitness", "unseen_deliv_rate", "unseen_collisions", "path", "notes"}
    for entry in index:
        assert required_keys.issubset(entry.keys())

    raw_json = json.loads((wdir / "index.json").read_text(encoding="utf-8"))
    assert len(raw_json) == 3

    latest = get_latest_option_b(wdir)
    assert latest is not None and latest["version"] == 2

    loaded = load_checkpoint(latest["path"], device=DEVICE)
    assert loaded["version"] == 2
    assert loaded["actor_state_dict"] is not None
    assert loaded["critic_state_dict"] is not None
