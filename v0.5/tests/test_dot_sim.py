"""Unit and integration tests for v0.4 CommandInterpreter, DotWarehouseSim, and teachers."""

from sim.command_interpreter import (
    DotInterpreter,
    ROS2Interpreter,
    WaypointCommand,
    resample_waypoints,
)
from sim.dot_sim import DotWarehouseSim
from sim.teacher_ortools import GreedyDotOrchestrator, HungarianTeacherOrchestrator
from sim.world_map import WorldMap


def test_resample_waypoints_preserves_actions_and_coarseness():
    cmds = [
        WaypointCommand(0, 0.0, 0.0, "MOVE"),
        WaypointCommand(0, 0.2, 0.0, "MOVE"),
        WaypointCommand(0, 0.4, 0.0, "MOVE"),
        WaypointCommand(0, 1.0, 0.0, "LOAD"),
        WaypointCommand(0, 1.1, 0.0, "MOVE"),
        WaypointCommand(0, 2.0, 0.0, "UNLOAD"),
    ]
    coarse = resample_waypoints(cmds, coarseness=0.5)
    # Keeps first, skips 0.2/0.4, keeps LOAD at 1.0, skips 1.1, keeps UNLOAD at 2.0
    assert len(coarse) == 3
    assert coarse[0].x == 0.0
    assert coarse[1].action == "LOAD"
    assert coarse[2].action == "UNLOAD"


def test_ros2_interpreter_stub_records_goals():
    ros = ROS2Interpreter(num_robots=2)
    ros.push_commands(
        1,
        [
            WaypointCommand(1, 1.5, 2.5, "MOVE"),
            WaypointCommand(1, 3.0, 0.6, "UNLOAD", item_uid="b1_i0", location_id="primary_line_1"),
        ],
    )
    assert len(ros.get_queue(1)) == 2
    assert len(ros.emitted_ros_goals) == 2
    assert ros.emitted_ros_goals[1]["topic"] == "/robot_1/navigate_to_pose"
    assert ros.emitted_ros_goals[1]["action"] == "UNLOAD"


def test_dot_sim_greedy_completes_batch():
    wm = WorldMap()
    sim = DotWarehouseSim(world_map=wm, num_robots=4, max_time=240.0, coarseness=0.3)
    sim.reset(seed=9001, num_batches=2, min_items_per_batch=2, max_items_per_batch=3)

    orch = GreedyDotOrchestrator()
    for _ in range(2400):
        orch.step_orchestrate(sim)
        info = sim.step(dt=0.1)
        if info.done:
            break

    metrics = sim.get_metrics()
    assert metrics.delivered == metrics.total_items
    assert metrics.delivery_rate == 1.0


def test_dot_sim_hungarian_teacher_completes_batch():
    wm = WorldMap()
    sim = DotWarehouseSim(world_map=wm, num_robots=4, max_time=240.0, coarseness=0.3)
    sim.reset(seed=9002, num_batches=3, min_items_per_batch=2, max_items_per_batch=3)

    teacher = HungarianTeacherOrchestrator()
    for step_idx in range(2400):
        if step_idx % 5 == 0:
            teacher.step_orchestrate(sim)
        info = sim.step(dt=0.1)
        if info.done:
            break

    metrics = sim.get_metrics()
    assert metrics.delivered == metrics.total_items
    assert metrics.delivery_rate == 1.0
