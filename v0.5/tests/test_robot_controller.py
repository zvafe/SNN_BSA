"""Unit and integration tests for v0.5 RobotController on the JTI Pipera layout."""

from sim.command_interpreter import DotInterpreter, ROS2Interpreter
from sim.dot_sim import DotWarehouseSim
from sim.robot_controller import RobotController
from sim.world_map import WorldMap


def _make_six_robot_controller(world_map: WorldMap) -> RobotController:
    spawn_pts = [world_map.get_node_pos(f"dock_{i}") for i in range(6)]
    interp = DotInterpreter(world_map=world_map, robot_positions=spawn_pts)
    return RobotController(world_map=world_map, interpreter=interp)


def test_six_robots_back_to_back_cp1_cp2_zero_collisions_zero_deadlocks() -> None:
    wm = WorldMap()
    ctrl = _make_six_robot_controller(wm)

    # 12 tasks total: 2 back-to-back trips per robot alternating CP1 and CP2
    tasks = [
        ("item_0", "bay_va_1", "cp1_start"),
        ("item_1", "bay_va_2", "cp2_in"),
        ("item_2", "bay_bur_1", "cp1_start"),
        ("item_3", "bay_ori_1", "cp2_in"),
        ("item_4", "bay_et_1", "cp1_start"),
        ("item_5", "bay_cres_1", "cp2_in"),
        ("item_6", "bay_et_2", "cp2_in"),
        ("item_7", "bay_cres_2", "cp1_start"),
        ("item_8", "bay_va_1", "cp2_in"),
        ("item_9", "bay_bur_1", "cp1_start"),
        ("item_10", "bay_ori_1", "cp1_start"),
        ("item_11", "bay_va_2", "cp2_in"),
    ]
    next_task_idx = 0
    for rid in range(6):
        uid, bay, intake = tasks[next_task_idx]
        next_task_idx += 1
        assert ctrl.assign_task(rid, uid, bay, intake)

    delivered = 0
    total_collisions = 0
    for _ in range(40):
        elapsed, events, metrics = ctrl.step_until_event(dt=0.1, max_wait_s=60.0)
        assert elapsed > 0.0
        total_collisions += metrics["collisions"]
        delivered += metrics["delivered_this_step"]
        assert metrics["max_dc_occupancy"] <= 2

        for ev in events:
            if ev.event_type == "ROBOT_IDLE" and ev.robot_id is not None:
                if next_task_idx < len(tasks):
                    uid, bay, intake = tasks[next_task_idx]
                    next_task_idx += 1
                    assert ctrl.assign_task(ev.robot_id, uid, bay, intake)

        if delivered == len(tasks):
            break

    assert delivered == len(tasks)
    assert total_collisions == 0
    assert ctrl.max_dc_occupancy <= 2
    assert ctrl.mid_corridor_traversals > 0
    assert ctrl.interpreter.total_blocked_steps == 0


def test_bidirectional_middle_corridor_no_deadlock_or_collision() -> None:
    """Two robots passing in opposite directions through CP1-CP2 corridor use dual lanes cleanly."""
    wm = WorldMap()
    p_n = wm.get_node_pos("p_n_mid")
    p_s = wm.get_node_pos("p_s_mid")
    spawn_pts = [
        (p_n[0] + 0.50, p_n[1]),  # robot 0 heading south through middle corridor to dock_0
        (p_s[0] - 0.50, p_s[1]),  # robot 1 heading north through middle corridor to kitchen_k
    ]
    interp = DotInterpreter(world_map=wm, robot_positions=spawn_pts)
    ctrl = RobotController(world_map=wm, interpreter=interp)

    assert ctrl.charge(0, "dock_0")
    assert ctrl.assign_task(1, "item_k", "kitchen_k", "cp1_start")

    for _ in range(300):
        ctrl.step(dt=0.1)

    assert ctrl.mid_corridor_traversals >= 2
    assert interp.total_collisions == 0
    assert interp.total_blocked_steps == 0


def test_dc_capacity_lock_enforced_and_wait_time_recorded() -> None:
    wm = WorldMap()
    # Place 4 robots just outside widened DC (eastbound & westbound) contending simultaneously
    wh_s_w = wm.get_node_pos("wh_s_w")
    spawn_pts = [
        (3.50, 0.90),                    # robot 0 eastbound -> dc_west
        (2.80, 0.90),                    # robot 1 eastbound -> dc_west
        (wh_s_w[0], 1.95),               # robot 2 westbound -> dc_e_wb
        (wh_s_w[0], wh_s_w[1]),          # robot 3 westbound -> dc_e_wb
    ]
    interp = DotInterpreter(world_map=wm, robot_positions=spawn_pts)
    ctrl = RobotController(world_map=wm, interpreter=interp, dc_capacity=2)

    assert ctrl.assign_task(0, "u0", "bay_va_1", "cp1_start")
    assert ctrl.assign_task(1, "u1", "bay_va_2", "cp2_in")
    assert ctrl.assign_task(2, "u2", "bay_bur_1", "cp1_start")
    assert ctrl.assign_task(3, "u3", "bay_ori_1", "cp2_in")

    total_dc_wait = 0.0
    max_dc_occ = 0
    total_collisions = 0
    for _ in range(600):
        _, metrics = ctrl.step(dt=0.1)
        total_dc_wait += metrics["dc_wait_time"]
        max_dc_occ = max(max_dc_occ, metrics["max_dc_occupancy"])
        total_collisions += metrics["collisions"]

    assert max_dc_occ <= 2
    assert total_dc_wait > 0.0
    assert total_collisions == 0
    assert interp.total_blocked_steps == 0


def test_battery_discharge_low_battery_override_and_recharge() -> None:
    wm = WorldMap()
    spawn_pts = [wm.get_node_pos("dock_0"), wm.get_node_pos("dock_1")]
    interp = DotInterpreter(world_map=wm, robot_positions=spawn_pts)
    ctrl = RobotController(
        world_map=wm,
        interpreter=interp,
        discharge_per_m=0.008,
        charge_rate_per_s=0.08,
        low_battery_soc=0.15,
        charge_target_soc=1.0,
    )

    # Start robot 0 with low SoC while unloaded -> should immediately emit LOW_BATTERY & route to dock
    ctrl.set_soc(0, 0.14)
    _, events, _ = ctrl.step_until_event(dt=0.1, max_wait_s=5.0)
    assert any(e.event_type == "LOW_BATTERY" and e.robot_id == 0 for e in events)
    assert ctrl.get_control_state(0).fsm_state in ("MOVING_TO_DOCK", "CHARGING")

    # Wait until robot 0 finishes recharging to 1.0 -> emits ROBOT_IDLE
    recharged = False
    for _ in range(10):
        _, events, _ = ctrl.step_until_event(dt=0.1, max_wait_s=30.0)
        if any(e.event_type == "ROBOT_IDLE" and e.robot_id == 0 for e in events):
            recharged = True
            break
    assert recharged
    assert ctrl.get_soc(0) >= 0.99

    # Robot 1 starts with 0.22 SoC, runs a long task that drops SoC <= 0.15 mid-trip;
    # it must finish UNLOAD first, then auto-route to nearest free dock.
    ctrl.set_soc(1, 0.22)
    assert ctrl.assign_task(1, "item_bat", "bay_ori_1", "cp1_start")
    saw_low_battery = False
    saw_unload = False
    for _ in range(20):
        _, events, metrics = ctrl.step_until_event(dt=0.1, max_wait_s=60.0)
        if metrics["delivered_this_step"] > 0:
            saw_unload = True
        if any(e.event_type == "LOW_BATTERY" and e.robot_id == 1 for e in events):
            saw_low_battery = True
            assert saw_unload
            break
    assert saw_low_battery
    assert ctrl.get_control_state(1).fsm_state in ("MOVING_TO_DOCK", "CHARGING")


def test_step_until_event_callbacks_and_dot_warehouse_sim_integration() -> None:
    wm = WorldMap()
    sim = DotWarehouseSim(world_map=wm, num_robots=6, max_time=180.0)
    sim.reset(
        seed=123,
        custom_batches=[
            [("virginia", "cp1_start"), ("burley", "cp2_in")],
            [("oriental", "cp1_start"), ("et", "cp2_in")],
        ],
    )
    ctrl = RobotController(world_map=wm, interpreter=sim.interpreter, sim=sim)

    pending = sim.batch_queue.get_pending_items()
    for rid, item in enumerate(pending[:4]):
        bays = sim.inventory.find_bays_for_item(item.item)
        assert bays
        assert ctrl.assign_task(rid, item.item_uid, bays[0], item.at_location)

    wave_fired = False

    def on_tick(t: float):
        nonlocal wave_fired
        if not wave_fired and t >= 1.0 - 1e-6:
            wave_fired = True
            return {"wave_released": True}
        return {}

    elapsed, events, metrics = ctrl.step_until_event(dt=0.1, max_wait_s=30.0, on_tick=on_tick)
    assert abs(elapsed - 1.0) < 1e-6
    assert any(e.event_type == "WAVE_RELEASED" for e in events)
    assert "dc_wait_time" in metrics
    assert "distance_traveled" in metrics
    assert "max_dc_occupancy" in metrics
    assert "collisions" in metrics
    assert "delivered_this_step" in metrics

    # Finish remaining deliveries via step_until_event
    for _ in range(20):
        _, events, _ = ctrl.step_until_event(dt=0.1, max_wait_s=60.0)
        if any(e.event_type == "EPISODE_DONE" for e in events):
            break

    assert sim.batch_queue.is_all_completed
    assert sim.get_metrics().collisions == 0


def test_ros2_interpreter_compatibility() -> None:
    wm = WorldMap()
    ros = ROS2Interpreter(num_robots=2)
    ctrl = RobotController(world_map=wm, interpreter=ros)

    assert ctrl.assign_task(0, "ros_item_1", "bay_va_1", "cp1_start")
    assert len(ros.get_queue(0)) > 2
    assert any(g["action"] == "LOAD" and g["location_id"] == "bay_va_1" for g in ros.emitted_ros_goals)
    assert any(g["action"] == "UNLOAD" and g["location_id"] == "cp1_start" for g in ros.emitted_ros_goals)

    assert ctrl.charge(1, "dock_2")
    assert any(g["location_id"] == "dock_2" for g in ros.emitted_ros_goals)

    ctrl.hold(0)
    assert ctrl.get_control_state(0).fsm_state == "HOLDING"
    assert len(ros.get_queue(0)) == 0
