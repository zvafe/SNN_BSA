"""Headless smoke tests for test_window_v2.SimulationController (no X11 display required)."""

from __future__ import annotations

import os
import random

import pytest

from test_window_v2 import TRAIL_MAXLEN, SimulationController


def test_greedy_backend_init_step_and_trail_buffer():
    ctrl = SimulationController(seed=42, num_robots=6)
    assert ctrl.backend_mode == "greedy"
    assert len(ctrl.available_models) >= 1
    assert ctrl.available_models[0].label == "Default Greedy"
    assert TRAIL_MAXLEN == 100

    # Initial trail buffer has 1 point per robot
    assert len(ctrl.trails) == 6
    for buf in ctrl.trails.values():
        assert buf.maxlen == 100
        assert len(buf) == 1

    # Step 110 times and verify rolling buffer caps at maxlen=100
    for _ in range(110):
        ctrl.step()

    assert ctrl.sim_time == pytest.approx(110 * ctrl.dt, abs=1e-4)
    for buf in ctrl.trails.values():
        assert len(buf) == 100

    # Trail toggle flips state
    assert ctrl.show_trail is True
    assert ctrl.toggle_trail() is False
    assert ctrl.toggle_trail() is True


def test_greedy_hot_deploy_and_hot_reorder_while_running():
    ctrl = SimulationController(seed=42, num_robots=6)

    # Step a few ticks so simulation is actively running
    for _ in range(5):
        ctrl.step()

    before_count = len(ctrl.order_entries)
    batch_id = ctrl.deploy_batch(
        [
            ("virginia", "primary_line_1"),
            ("burley", "primary_line_2"),
            ("oriental", "primary_line_1"),
        ]
    )
    assert len(ctrl.order_entries) == before_count + 3
    assert any(e.batch_id == batch_id for e in ctrl.order_entries)

    pending = [e for e in ctrl.order_entries if e.status == "PENDING"]
    assert len(pending) >= 3
    second_uid = pending[1].uid
    third_uid = pending[2].uid

    # Move Up
    assert ctrl.reorder_pending("up", selected_uid=second_uid) is True
    pending_after_up = [e for e in ctrl.order_entries if e.status == "PENDING"]
    assert pending_after_up[0].uid == second_uid

    # Move Down
    assert ctrl.reorder_pending("down", selected_uid=second_uid) is True
    pending_after_down = [e for e in ctrl.order_entries if e.status == "PENDING"]
    assert pending_after_down[1].uid == second_uid

    # Boost to Top
    assert ctrl.reorder_pending("top", selected_uid=third_uid) is True
    pending_after_top = [e for e in ctrl.order_entries if e.status == "PENDING"]
    assert pending_after_top[0].uid == third_uid

    # Verify BatchQueue.get_pending_items() reflects the new order
    bq_uids = [it.item_uid for it in ctrl.greedy_sim.batch_queue.get_pending_items()]
    assert bq_uids[0] == third_uid

    # Shuffle
    before_shuf = [e.uid for e in ctrl.order_entries if e.status == "PENDING"]
    assert ctrl.reorder_pending("shuffle", rng=random.Random(7)) is True
    after_shuf = [e.uid for e in ctrl.order_entries if e.status == "PENDING"]
    assert set(before_shuf) == set(after_shuf)
    assert before_shuf != after_shuf

    # Step after hot-deploy & reorder should run cleanly
    for _ in range(10):
        ctrl.step()
    assert ctrl.get_metrics()["sim_time_s"] > 0.0


def test_switch_to_snn_backend_hot_deploy_and_reorder():
    ctrl = SimulationController(seed=42, num_robots=6)

    snn_entries = [m for m in ctrl.available_models if m.backend != "greedy"]
    if not snn_entries:
        pytest.skip("No SNN weights available yet (awaiting Option B or Option A weights).")

    # Prefer Option B if available and trained, otherwise Option A legacy
    chosen = next(
        (m for m in snn_entries if m.backend == "option_b" and m.path and os.path.exists(m.path)),
        snn_entries[0],
    )
    msg = ctrl.select_model(chosen.label)
    assert "Loaded" in msg
    assert ctrl.backend_mode in ("option_a", "option_b")

    # Step a few ticks in SNN mode
    for _ in range(5):
        ctrl.step()
    assert ctrl.sim_time > 0.0

    # Hot-deploy new batch in SNN mode
    before_count = len(ctrl.order_entries)
    ctrl.deploy_batch(
        [
            ("casing", "primary_line_1"),
            ("virginia", "primary_line_2"),
        ]
    )
    assert len(ctrl.order_entries) == before_count + 2

    # Hot-reorder pending items in SNN mode
    pending = [e for e in ctrl.order_entries if e.status == "PENDING"]
    assert len(pending) >= 2
    target_uid = pending[-1].uid
    assert ctrl.reorder_pending("top", selected_uid=target_uid) is True
    new_pending = [e for e in ctrl.order_entries if e.status == "PENDING"]
    assert new_pending[0].uid == target_uid

    # Verify GPU priority tensor reflects top priority for boosted item
    top_slot = new_pending[0].gpu_slot
    assert top_slot is not None
    top_prio = float(ctrl.gpu_env.item_priority[0, top_slot].item())
    for other in new_pending[1:]:
        assert top_prio > float(ctrl.gpu_env.item_priority[0, other.gpu_slot].item())

    # Step again after reorder
    for _ in range(5):
        ctrl.step()

    # Switch back to Greedy
    ctrl.select_model("Default Greedy")
    assert ctrl.backend_mode == "greedy"
