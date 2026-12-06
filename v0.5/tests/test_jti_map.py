"""Tests for the JTI Pipera 2D/SDF simulation map and roadmap."""

from sim.dot_sim import DotWarehouseSim
from sim.teacher_ortools import GreedyDotOrchestrator
from sim.world_map import WorldMap


def test_jti_map_dimensions_and_semantics() -> None:
    wm = WorldMap()
    assert wm.width_m == 10.4
    assert wm.height_m == 5.0

    bays = wm.get_bays()
    intakes = wm.get_delivery_stations()
    docks = wm.get_charging_docks()

    assert len(bays) == 9
    assert "kitchen_k" in bays
    assert set(intakes.keys()) == {"cp1_start", "cp2_in"}
    assert set(docks.keys()) == {f"dock_{i}" for i in range(6)}


def test_jti_semantic_nodes_collision_free() -> None:
    wm = WorldMap()
    for nid in (
        list(wm.get_bays().keys())
        + list(wm.get_delivery_stations().keys())
        + list(wm.get_charging_docks().keys())
    ):
        x, y = wm.get_node_pos(nid)
        assert wm.is_point_free(x, y, margin=0.20), f"Node {nid} at ({x}, {y}) is not free at margin=0.20"


def test_jti_directed_paths_and_waypoints_free() -> None:
    wm = WorldMap()
    docks = list(wm.get_charging_docks().keys())
    bays = list(wm.get_bays().keys())
    intakes = list(wm.get_delivery_stations().keys())

    # Every dock -> every bay -> every intake -> every dock
    for dock in docks:
        dock_pos = wm.get_node_pos(dock)
        for bay in bays:
            bay_pos = wm.get_node_pos(bay)
            path_db = wm.plan_path(dock_pos, bay_pos)
            assert path_db, f"No path from {dock} to {bay}"
            for wx, wy in path_db:
                assert wm.is_point_free(wx, wy, margin=0.08), f"Waypoint ({wx}, {wy}) blocked on {dock}->{bay}"

            for intake in intakes:
                intake_pos = wm.get_node_pos(intake)
                path_bi = wm.plan_path(bay_pos, intake_pos)
                assert path_bi, f"No path from {bay} to {intake}"
                for wx, wy in path_bi:
                    assert wm.is_point_free(wx, wy, margin=0.08), f"Waypoint ({wx}, {wy}) blocked on {bay}->{intake}"

                path_id = wm.plan_path(intake_pos, dock_pos)
                assert path_id, f"No path from {intake} to {dock}"
                for wx, wy in path_id:
                    assert wm.is_point_free(wx, wy, margin=0.08), f"Waypoint ({wx}, {wy}) blocked on {intake}->{dock}"


def test_overhead_conveyor_passable_underneath() -> None:
    wm = WorldMap()
    assert wm.is_segment_free((3.3, 1.0), (3.3, 3.5))


def test_jti_two_batch_greedy_delivery() -> None:
    wm = WorldMap()
    sim = DotWarehouseSim(world_map=wm, num_robots=4, max_time=180.0)
    sim.reset(seed=42, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)
    orch = GreedyDotOrchestrator()
    for _ in range(1800):
        orch.step_orchestrate(sim)
        info = sim.step(dt=0.1)
        if info.done:
            break
    metrics = sim.get_metrics()
    assert metrics.delivery_rate == 1.0
