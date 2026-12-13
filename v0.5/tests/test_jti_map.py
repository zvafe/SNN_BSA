"""Tests for the widened JTI Pipera 2D/SDF simulation map and roadmap."""

import math

from sim.dot_sim import DotWarehouseSim
from sim.teacher_ortools import GreedyDotOrchestrator
from sim.world_map import WorldMap


def test_jti_map_dimensions_and_semantics() -> None:
    wm = WorldMap()
    assert wm.width_m == 12.6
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
        assert wm.is_point_free(x, y, margin=0.16), f"Node {nid} at ({x}, {y}) is not free at margin=0.16"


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
                assert wm.is_point_free(wx, wy, margin=0.16), f"Waypoint ({wx}, {wy}) blocked on {dock}->{bay}"

            for intake in intakes:
                intake_pos = wm.get_node_pos(intake)
                path_bi = wm.plan_path(bay_pos, intake_pos)
                assert path_bi, f"No path from {bay} to {intake}"
                for wx, wy in path_bi:
                    assert wm.is_point_free(wx, wy, margin=0.16), f"Waypoint ({wx}, {wy}) blocked on {bay}->{intake}"

                path_id = wm.plan_path(intake_pos, dock_pos)
                assert path_id, f"No path from {intake} to {dock}"
                for wx, wy in path_id:
                    assert wm.is_point_free(wx, wy, margin=0.16), f"Waypoint ({wx}, {wy}) blocked on {intake}->{dock}"


def test_all_roadmap_corners_clear_for_robot_radius() -> None:
    """Verify no 2-edge corner cut (at arrival_tol=0.14m) clips any wall for r=0.16m."""
    wm = WorldMap()
    arrival_tol = 0.14
    robot_radius = 0.16

    for u, v in wm.edges:
        pu = wm.get_node_pos(u)
        pv = wm.get_node_pos(v)
        du = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
        if du < 1e-6:
            continue
        t_cut = max(0.0, 1.0 - arrival_tol / du)
        p_cut = (pu[0] + t_cut * (pv[0] - pu[0]), pu[1] + t_cut * (pv[1] - pu[1]))
        for w, _ in wm.adj.get(v, []):
            if w == u:
                continue
            pw = wm.get_node_pos(w)
            assert wm.is_segment_free(p_cut, pw, margin=robot_radius), (
                f"Corner cut {u}->{v}->{w} clips wall for robot_radius={robot_radius}"
            )


def test_overhead_conveyor_passable_underneath_dual_lane() -> None:
    wm = WorldMap()
    mid_x = wm.get_node_pos("p_n_mid")[0]
    assert wm.is_segment_free((mid_x, 1.0), (mid_x, 3.5), margin=0.16)
    assert wm.is_segment_free((mid_x - 0.22, 1.0), (mid_x - 0.22, 3.5), margin=0.16)
    assert wm.is_segment_free((mid_x + 0.22, 1.0), (mid_x + 0.22, 3.5), margin=0.16)


def test_middle_corridor_bidirectional_and_used_from_cp2() -> None:
    wm = WorldMap()
    assert ("p_n_mid", "p_s_mid") in wm.edges
    assert ("p_s_mid", "p_n_mid") in wm.edges

    # Every return trip from cp2_in to a dock or warehouse bay should cut south via p_n_mid -> p_s_mid
    for dst in ("dock_0", "bay_va_1", "bay_et_1"):
        node_path = wm._dijkstra_nodes("cp2_in", dst)
        assert node_path is not None
        pairs = list(zip(node_path, node_path[1:]))
        assert ("p_n_mid", "p_s_mid") in pairs, f"Expected cp2_in -> {dst} to traverse middle corridor, got {node_path}"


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
    assert metrics.wall_blocked_steps == 0
    assert metrics.mid_corridor_traversals > 0
