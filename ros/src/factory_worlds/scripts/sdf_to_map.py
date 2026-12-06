#!/usr/bin/env python3
"""
sdf_to_map.py - Programmatically rasterizes Gazebo Harmonic SDF geometry into:
1. layout_a.pgm (2D occupancy grid)
2. layout_a.yaml (ROS 2 Map Server config)
3. layout_a_roadmap.json (Topological lane roadmap for MAPF and dispatcher)
"""

import os
import json
import numpy as np

def generate_layout_a_map(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    # 8.0m x 6.0m floor at 0.02m / pixel -> 400 x 300 pixels
    resolution = 0.02
    width_m = 8.0
    height_m = 6.0
    nx = int(width_m / resolution) # 400
    ny = int(height_m / resolution) # 300
    
    # 254 = free, 0 = occupied
    grid = np.full((ny, nx), 254, dtype=np.uint8)

    def draw_box(cx, cy, sx, sy):
        min_x = max(0, int((cx - sx / 2.0) / resolution))
        max_x = min(nx, int((cx + sx / 2.0) / resolution))
        min_y = max(0, int((cy - sy / 2.0) / resolution))
        max_y = min(ny, int((cy + sy / 2.0) / resolution))
        grid[min_y:max_y, min_x:max_x] = 0

    # Outer perimeter walls
    draw_box(4.0, 0.05, 8.0, 0.10) # South
    draw_box(4.0, 5.95, 8.0, 0.10) # North
    draw_box(0.05, 3.0, 0.10, 6.0) # West
    draw_box(7.95, 3.0, 0.10, 6.0) # East

    # North bay dividers (X: 0.6, 1.8, 3.0, 4.2, 5.4, 6.6; Y: 5.4, size: 0.08 x 1.2)
    for x in [0.6, 1.8, 3.0, 4.2, 5.4, 6.6]:
        draw_box(x, 5.4, 0.08, 1.2)

    # South intake dividers (X: 0.7, 2.25, 3.8; Y: 0.6, size: 0.08 x 1.2)
    for x in [0.7, 2.25, 3.8]:
        draw_box(x, 0.6, 0.08, 1.2)

    # Central corridor islands (2.0, 3.0, 1.6 x 1.4) and (5.2, 3.0, 1.6 x 1.4)
    draw_box(2.0, 3.0, 1.6, 1.4)
    draw_box(5.2, 3.0, 1.6, 1.4)

    # Save PGM (P5 binary format, inverted Y for ROS coordinate frame: row 0 is y_max in image, but ROS expects bottom-left origin)
    pgm_path = os.path.join(output_dir, "layout_a.pgm")
    ros_grid = np.flipud(grid)
    with open(pgm_path, "wb") as f:
        f.write(f"P5\n{nx} {ny}\n255\n".encode("ascii"))
        f.write(ros_grid.tobytes())

    # Save YAML
    yaml_path = os.path.join(output_dir, "layout_a.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"""image: layout_a.pgm
mode: trinary
resolution: {resolution}
origin: [0.0, 0.0, 0.0]
negate: 0
occupied_thresh: 0.65
free_thresh: 0.196
""")

    # Generate Topological Roadmap
    roadmap = {
        "metadata": {
            "layout": "Layout A",
            "floor_size": [width_m, height_m],
            "units": "meters"
        },
        "nodes": {
            # Storage Bays (North)
            "bay_virginia_a1": {"pos": [1.2, 5.4], "type": "bay", "spur": True, "material": "Virginia A1"},
            "bay_virginia_a2": {"pos": [2.4, 5.4], "type": "bay", "spur": True, "material": "Virginia A2"},
            "bay_burley_b1":   {"pos": [3.6, 5.4], "type": "bay", "spur": True, "material": "Burley B1"},
            "bay_oriental_c1": {"pos": [4.8, 5.4], "type": "bay", "spur": True, "material": "Oriental C1"},
            "bay_casing_d1":   {"pos": [6.0, 5.4], "type": "bay", "spur": True, "material": "Casing D1"},

            # Primary Intakes (South)
            "primary_line_1":  {"pos": [1.5, 0.6], "type": "intake", "spur": True, "line_id": 1},
            "primary_line_2":  {"pos": [3.0, 0.6], "type": "intake", "spur": True, "line_id": 2},

            # East Berths / Charging Docks
            "dock_0": {"pos": [7.2, 1.2], "type": "dock", "spur": True, "dock_id": 0},
            "dock_1": {"pos": [7.2, 1.8], "type": "dock", "spur": True, "dock_id": 1},
            "dock_2": {"pos": [7.2, 2.4], "type": "dock", "spur": True, "dock_id": 2},
            "dock_3": {"pos": [7.2, 3.0], "type": "dock", "spur": True, "dock_id": 3},
            "dock_4": {"pos": [7.2, 3.6], "type": "dock", "spur": True, "dock_id": 4},
            "dock_5": {"pos": [7.2, 4.2], "type": "dock", "spur": True, "dock_id": 5},

            # Transit Intersections & Corridor Waypoints
            # North Main Corridor (Y = 4.5)
            "w_n_west":  {"pos": [0.6, 4.5], "type": "waypoint"},
            "w_n_va1":   {"pos": [1.2, 4.5], "type": "waypoint"},
            "w_n_va2":   {"pos": [2.4, 4.5], "type": "waypoint"},
            "w_n_mid":   {"pos": [3.6, 4.5], "type": "waypoint"},
            "w_n_ori":   {"pos": [4.8, 4.5], "type": "waypoint"},
            "w_n_cas":   {"pos": [6.0, 4.5], "type": "waypoint"},
            "w_n_east":  {"pos": [6.8, 4.5], "type": "waypoint"},

            # South Main Corridor (Y = 1.5)
            "w_s_west":  {"pos": [0.6, 1.5], "type": "waypoint"},
            "w_s_in1":   {"pos": [1.5, 1.5], "type": "waypoint"},
            "w_s_in2":   {"pos": [3.0, 1.5], "type": "waypoint"},
            "w_s_mid":   {"pos": [3.6, 1.5], "type": "waypoint"},
            "w_s_east":  {"pos": [6.8, 1.5], "type": "waypoint"},

            # Vertical Bypass Spines
            "w_mid_west": {"pos": [0.6, 3.0], "type": "waypoint"}, # West transit corridor
            "w_mid_cen":  {"pos": [3.6, 3.0], "type": "waypoint"}, # Center transit spine
            "w_e_d0":     {"pos": [6.8, 1.2], "type": "waypoint"},
            "w_e_d1":     {"pos": [6.8, 1.8], "type": "waypoint"},
            "w_e_d2":     {"pos": [6.8, 2.4], "type": "waypoint"},
            "w_e_d3":     {"pos": [6.8, 3.0], "type": "waypoint"},
            "w_e_d4":     {"pos": [6.8, 3.6], "type": "waypoint"},
            "w_e_d5":     {"pos": [6.8, 4.2], "type": "waypoint"},
        },
        "edges": [
            # Directed Main Corridor Circulation Loop (Blueprint Tier 2 Directed Lane Graph)
            # 1. North Corridor: strictly Westbound
            ["w_n_east", "w_n_cas"], ["w_n_cas", "w_n_ori"], ["w_n_ori", "w_n_mid"],
            ["w_n_mid", "w_n_va2"], ["w_n_va2", "w_n_va1"], ["w_n_va1", "w_n_west"],

            # 2. West Vertical Spine: strictly Southbound
            ["w_n_west", "w_mid_west"], ["w_mid_west", "w_s_west"],

            # 3. Central Vertical Spine: strictly Southbound (express from North bays to South intakes)
            ["w_n_mid", "w_mid_cen"], ["w_mid_cen", "w_s_mid"],

            # 4. South Corridor: strictly Eastbound
            ["w_s_west", "w_s_in1"], ["w_s_in1", "w_s_in2"], ["w_s_in2", "w_s_mid"], ["w_s_mid", "w_s_east"],

            # 5. South Corridor -> East Corridor Entry
            ["w_s_east", "w_e_d0"], ["w_s_east", "w_e_d1"],

            # 6. East Dock Spine: strictly Northbound
            ["w_e_d0", "w_e_d1"], ["w_e_d1", "w_e_d2"], ["w_e_d2", "w_e_d3"],
            ["w_e_d3", "w_e_d4"], ["w_e_d4", "w_e_d5"], ["w_e_d5", "w_n_east"],

            # 7. North Storage Bay Spurs (Exclusive bay lock)
            ["w_n_va1", "bay_virginia_a1"], ["bay_virginia_a1", "w_n_va1"],
            ["w_n_va2", "bay_virginia_a2"], ["bay_virginia_a2", "w_n_va2"],
            ["w_n_mid", "bay_burley_b1"],   ["bay_burley_b1", "w_n_mid"],
            ["w_n_ori", "bay_oriental_c1"], ["bay_oriental_c1", "w_n_ori"],
            ["w_n_cas", "bay_casing_d1"],   ["bay_casing_d1", "w_n_cas"],

            # 8. South Intake Spurs (Exclusive intake line lock)
            ["w_s_in1", "primary_line_1"], ["primary_line_1", "w_s_in1"],
            ["w_s_in2", "primary_line_2"], ["primary_line_2", "w_s_in2"],

            # 9. East Charging Dock Spurs (Exclusive dock berth lock)
            ["w_e_d0", "dock_0"], ["dock_0", "w_e_d0"],
            ["w_e_d1", "dock_1"], ["dock_1", "w_e_d1"],
            ["w_e_d2", "dock_2"], ["dock_2", "w_e_d2"],
            ["w_e_d3", "dock_3"], ["dock_3", "w_e_d3"],
            ["w_e_d4", "dock_4"], ["dock_4", "w_e_d4"],
            ["w_e_d5", "dock_5"], ["dock_5", "w_e_d5"],
        ]
    }

    roadmap_path = os.path.join(output_dir, "layout_a_roadmap.json")
    with open(roadmap_path, "w") as f:
        json.dump(roadmap, f, indent=2)

    print(f"Successfully generated Layout A map and roadmap:")
    print(f"  - Occupancy Grid: {pgm_path} ({nx}x{ny})")
    print(f"  - Map Config:     {yaml_path}")
    print(f"  - Roadmap Graph:  {roadmap_path} ({len(roadmap['nodes'])} nodes, {len(roadmap['edges'])} edges)")

if __name__ == "__main__":
    import sys
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "maps")
    generate_layout_a_map(out_dir)
