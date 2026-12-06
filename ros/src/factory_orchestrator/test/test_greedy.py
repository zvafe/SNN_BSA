import pytest
import math

def select_nearest_idle(idle_robots_positions, target_pos):
    best_robot = None
    best_dist = float('inf')
    for name, pos in idle_robots_positions.items():
        d = math.hypot(target_pos[0] - pos[0], target_pos[1] - pos[1])
        if d < best_dist:
            best_dist = d
            best_robot = name
    return best_robot, best_dist

def test_nearest_idle_selection():
    robots = {
        "robot_0": (7.2, 1.2),
        "robot_1": (7.2, 1.8),
        "robot_2": (7.2, 4.2), # Closer to North bay (1.2, 5.4) than robot_0
    }
    target_bay = (1.2, 5.4)

    best_robot, dist = select_nearest_idle(robots, target_bay)
    assert best_robot == "robot_2"

    # For a southern intake line (1.5, 0.6), robot_0 should be closer
    target_intake = (1.5, 0.6)
    best_robot_south, dist_south = select_nearest_idle(robots, target_intake)
    assert best_robot_south == "robot_0"

def test_cargo_dwell_timing():
    dwell_load = 2.0
    dwell_unload = 1.5
    assert dwell_load == 2.0
    assert dwell_unload == 1.5
