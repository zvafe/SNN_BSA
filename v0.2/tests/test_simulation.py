"""Tests for the 2D Khepera 4 Greedy Orchestration Simulation."""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sim import (
    BatchQueue,
    GreedyOrchestrator,
    Khepera4Robot,
    RobotTaskState,
    StorageInventory,
    WarehouseSimulation,
    WorldMap,
    generate_random_batches,
)


def test_world_map_from_sdf():
    wm = WorldMap()
    assert wm.width_m == pytest.approx(8.0)
    assert wm.height_m == pytest.approx(6.0)
    assert len(wm.obstacles) > 0
    assert len(wm.get_bays()) == 5
    assert len(wm.get_delivery_stations()) == 2
    assert len(wm.get_charging_docks()) == 6
    # Center of open corridor should be free
    assert wm.is_point_free(3.6, 4.5, margin=0.07)
    # Inside corridor island (2.0, 3.0) should be occupied
    assert not wm.is_point_free(2.0, 3.0, margin=0.07)


def test_khepera4_front_ultrasonic_detects_wall_and_robot():
    wm = WorldMap()
    r1 = Khepera4Robot(robot_id="r1", x=4.0, y=4.5, theta=0.0)
    # Facing east towards east wall (~4.0m away, clamped to max_range=2.0m)
    us_clear = r1.sense_front_ultrasonic(wm, [r1])
    assert len(us_clear.rays) == 5
    assert us_clear.min_distance == pytest.approx(2.0, abs=0.05)

    # Place r2 0.50m directly ahead of r1
    r2 = Khepera4Robot(robot_id="r2", x=4.50, y=4.5, theta=math.pi)
    us_robot = r1.sense_front_ultrasonic(wm, [r1, r2])
    # Sensor is at x + 0.0636, r2 edge is at 4.50 - 0.07 = 4.43 -> ~0.366m
    assert us_robot.min_distance < 0.40
    assert us_robot.min_distance > 0.30


def test_batch_queue_markdown_and_validation():
    inv = StorageInventory()
    wm = WorldMap()
    stations = sorted(wm.get_delivery_stations().keys())

    bq = BatchQueue(valid_items=inv.valid_items, valid_locations=stations)
    bq.add_batch(123, [("virginia", "primary_line_1"), ("burley", "primary_line_2")], queue_order=1)
    bq.add_batch(144, [("casing", "primary_line_1")], queue_order=2)

    md = bq.to_markdown_table()
    assert "# Batch Queue" in md
    assert "| **1** | **123** | virginia | primary_line_1 |" in md
    assert "|  |  | burley | primary_line_2 |" in md
    assert "| **2** | **144** | casing | primary_line_1 |" in md

    with pytest.raises(ValueError):
        bq.add_batch(999, [("nonexistent_item", "primary_line_1")])

    with pytest.raises(ValueError):
        bq.add_batch(998, [("virginia", "fake_station")])


def test_random_batches_only_real_items_and_locations():
    inv = StorageInventory()
    wm = WorldMap()
    stations = sorted(wm.get_delivery_stations().keys())
    rng = np.random.default_rng(123)

    bq = generate_random_batches(
        valid_items=inv.valid_items,
        valid_delivery_points=stations,
        num_batches=5,
        rng=rng,
    )
    assert len(bq.batches) == 5
    for batch in bq.batches:
        for item in batch.items:
            assert item.item in inv.valid_items
            assert item.at_location in stations


def test_initial_conditions_and_return_to_dock():
    wm = WorldMap()
    inv = StorageInventory()
    stations = sorted(wm.get_delivery_stations().keys())
    empty_bq = BatchQueue(valid_items=inv.valid_items, valid_locations=stations)

    sim = WarehouseSimulation(
        world_map=wm,
        inventory=inv,
        batch_queue=empty_bq,
        num_docked_robots=4,
        num_random_robots=2,
        seed=7,
    )

    docked = [
        rid for rid, a in sim.orchestrator.assignments.items()
        if a.state == RobotTaskState.DOCKED
    ]
    returning = [
        rid for rid, a in sim.orchestrator.assignments.items()
        if a.state == RobotTaskState.RETURNING_TO_DOCK
    ]
    assert len(docked) == 4
    assert len(returning) == 2

    metrics = sim.run(max_time=45.0, dt=0.05)
    assert metrics["total_collisions"] == 0
    assert sim.is_done()
    assert all(
        a.state == RobotTaskState.DOCKED
        for a in sim.orchestrator.assignments.values()
    )


def test_greedy_assigns_closest_robot_to_product_bay():
    wm = WorldMap()
    inv = StorageInventory()
    stations = sorted(wm.get_delivery_stations().keys())
    bq = BatchQueue(valid_items=inv.valid_items, valid_locations=stations)
    bq.add_batch(101, [("casing", "primary_line_1")])

    orch = GreedyOrchestrator(wm, inv, bq)
    # bay_casing_d1 is at (6.0, 5.4). Place r_far at (1.2, 4.5) and r_near at (6.0, 4.5).
    r_far = Khepera4Robot(robot_id="r_far", x=1.2, y=4.5, theta=0.0)
    r_near = Khepera4Robot(robot_id="r_near", x=6.0, y=4.5, theta=0.0)
    orch.register_robot_on_dock("r_far", "dock_0")
    orch.register_robot_on_dock("r_near", "dock_1")

    orch.dispatch({"r_far": r_far, "r_near": r_near}, sim_time=0.0)
    assert orch.assignments["r_near"].state == RobotTaskState.MOVING_TO_BAY
    assert orch.assignments["r_far"].state == RobotTaskState.DOCKED


def test_random_robot_assigned_order_immediately_if_closest():
    wm = WorldMap()
    inv = StorageInventory()
    stations = sorted(wm.get_delivery_stations().keys())
    bq = BatchQueue(valid_items=inv.valid_items, valid_locations=stations)
    bq.add_batch(102, [("virginia", "primary_line_1")])

    orch = GreedyOrchestrator(wm, inv, bq)
    # Docked robot at dock_0 (7.2, 1.2), random robot near bay_virginia_a1 (1.2, 5.4)
    r_docked = Khepera4Robot(robot_id="r_docked", x=7.2, y=1.2, theta=math.pi)
    r_random = Khepera4Robot(robot_id="r_random", x=1.2, y=4.5, theta=0.0)
    orch.register_robot_on_dock("r_docked", "dock_0")
    claimed_dock = orch.register_robot_return_to_dock(r_random)
    assert orch.assignments["r_random"].state == RobotTaskState.RETURNING_TO_DOCK
    assert claimed_dock is not None

    orch.dispatch({"r_docked": r_docked, "r_random": r_random}, sim_time=0.0)
    assert orch.assignments["r_random"].state == RobotTaskState.MOVING_TO_BAY
    assert orch.dock_occupants[claimed_dock] is None
    assert orch.assignments["r_docked"].state == RobotTaskState.DOCKED


def test_waiting_line_at_same_station_no_bumping():
    wm = WorldMap()
    inv = StorageInventory()
    stations = sorted(wm.get_delivery_stations().keys())
    bq = BatchQueue(valid_items=inv.valid_items, valid_locations=stations)
    # 3 items all going to primary_line_1 at the same time
    bq.add_batch(
        200,
        [
            ("virginia", "primary_line_1"),
            ("burley", "primary_line_1"),
            ("oriental", "primary_line_1"),
        ],
    )

    sim = WarehouseSimulation(
        world_map=wm,
        inventory=inv,
        batch_queue=bq,
        num_docked_robots=4,
        num_random_robots=0,
        queue_spacing=0.24,
        seed=11,
    )

    # Verify slot spacing invariant
    p0 = sim.orchestrator.get_station_slot_position("primary_line_1", 0)
    p1 = sim.orchestrator.get_station_slot_position("primary_line_1", 1)
    p2 = sim.orchestrator.get_station_slot_position("primary_line_1", 2)
    assert math.hypot(p1[0] - p0[0], p1[1] - p0[1]) == pytest.approx(0.24, abs=1e-4)
    assert math.hypot(p2[0] - p1[0], p2[1] - p1[1]) == pytest.approx(0.24, abs=1e-4)

    metrics = sim.run(max_time=120.0, dt=0.05)
    assert metrics["all_batches_completed"] is True
    assert metrics["completed_deliveries"] == 3
    assert metrics["total_collisions"] == 0
    assert metrics["min_inter_robot_dist_m"] >= 0.14


def test_end_to_end_random_batches():
    sim = WarehouseSimulation(num_docked_robots=4, num_random_robots=2, seed=42)
    metrics = sim.run(max_time=240.0, dt=0.05)
    assert metrics["all_batches_completed"] is True
    assert metrics["total_collisions"] == 0
    assert metrics["min_inter_robot_dist_m"] >= 0.14
    assert sim.is_done()
