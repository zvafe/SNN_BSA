import pytest
import os
import json
from factory_traffic_manager.roadmap import Roadmap

@pytest.fixture
def sample_roadmap(tmp_path):
    rm_data = {
        "nodes": {
            "dock_0": {"pos": [7.2, 1.2], "type": "dock", "spur": True},
            "w_e_d0": {"pos": [6.8, 1.2], "type": "waypoint"},
            "w_s_east": {"pos": [6.8, 1.5], "type": "waypoint"},
            "w_s_in1": {"pos": [1.5, 1.5], "type": "waypoint"},
            "bay_1": {"pos": [1.5, 5.4], "type": "bay", "spur": True}
        },
        "edges": [
            ["dock_0", "w_e_d0"], ["w_e_d0", "dock_0"],
            ["w_e_d0", "w_s_east"], ["w_s_east", "w_e_d0"],
            ["w_s_east", "w_s_in1"], ["w_s_in1", "w_s_east"],
            ["w_s_in1", "bay_1"], ["bay_1", "w_s_in1"]
        ]
    }
    p = tmp_path / "test_rm.json"
    with open(p, "w") as f:
        json.dump(rm_data, f)
    rm = Roadmap(str(p))
    return rm

def test_shortest_path_found(sample_roadmap):
    path, cost = sample_roadmap.shortest_path("dock_0", "bay_1")
    assert path is not None
    assert path[0] == "dock_0"
    assert path[-1] == "bay_1"
    assert cost > 0.0

def test_exclusive_spur_locking(sample_roadmap):
    # Lock bay_1 for robot_0
    assert sample_roadmap.acquire_lock("bay_1", "robot_0") is True
    # robot_1 should fail to acquire lock
    assert sample_roadmap.acquire_lock("bay_1", "robot_1") is False

    # robot_1 cannot route into locked bay_1
    path, _ = sample_roadmap.shortest_path("dock_0", "bay_1", reserved_by="robot_1")
    assert path is None

    # robot_0 CAN route into its own locked bay
    path, _ = sample_roadmap.shortest_path("dock_0", "bay_1", reserved_by="robot_0")
    assert path is not None

    # Release lock
    sample_roadmap.release_lock("bay_1", "robot_0")
    assert sample_roadmap.acquire_lock("bay_1", "robot_1") is True
