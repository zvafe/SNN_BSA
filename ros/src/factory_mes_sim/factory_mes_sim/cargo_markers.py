"""
RViz2 Visualization Marker Publisher for Robot Cargo Payloads.
Displays color-coded ingredient cubes above AMR chassis without Gazebo entity mutation.
"""

from typing import Dict
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA

# RGBA colors for each leaf / casing ingredient
INGREDIENT_COLORS = {
    'virginia': ColorRGBA(r=0.95, g=0.85, b=0.15, a=0.95),  # Golden Yellow
    'burley':   ColorRGBA(r=0.50, g=0.28, b=0.12, a=0.95),  # Deep Brown
    'oriental': ColorRGBA(r=0.95, g=0.45, b=0.10, a=0.95),  # Warm Orange
    'casing':   ColorRGBA(r=0.60, g=0.15, b=0.60, a=0.95),  # Rich Purple
    'default':  ColorRGBA(r=0.70, g=0.70, b=0.70, a=0.95)   # Light Gray
}

def create_cargo_marker_array(robot_cargos: Dict[str, dict], current_time) -> MarkerArray:
    """
    robot_cargos: robot_name -> {'cargo': dict[ingredient, qty], 'pos': (x,y)}
    """
    marker_array = MarkerArray()

    for idx, (robot_name, data) in enumerate(robot_cargos.items()):
        cargo = data.get('cargo', {})
        marker = Marker()
        marker.header.frame_id = f"{robot_name}/base_link"
        marker.header.stamp = current_time
        marker.ns = "fleet_cargo"
        marker.id = idx

        if not cargo or sum(cargo.values()) == 0:
            marker.action = Marker.DELETE
        else:
            marker.action = Marker.ADD
            marker.type = Marker.CUBE
            # Position box neatly above Khepera IV chassis (0.05m tall)
            marker.pose.position.x = 0.0
            marker.pose.position.y = 0.0
            marker.pose.position.z = 0.12
            marker.pose.orientation.w = 1.0

            # Khepera diameter is 0.14m; box size 0.07m cube
            marker.scale.x = 0.07
            marker.scale.y = 0.07
            marker.scale.z = 0.07

            # Determine dominant ingredient color
            primary_ing = next(iter(cargo.keys()), 'default')
            marker.color = INGREDIENT_COLORS.get(primary_ing, INGREDIENT_COLORS['default'])

        marker_array.markers.append(marker)

    return marker_array
