import os
import json
import subprocess
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    SetEnvironmentVariable
)
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_robot_description(xacro_path, robot_name, role="base_link", color_rgb="0.10 0.45 0.90"):
    cmd = [
        'xacro', xacro_path,
        f'robot_name:={robot_name}',
        f'role:={role}',
        f'color_rgb:={color_rgb}'
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return result.stdout

def launch_setup(context, *args, **kwargs):
    desc_pkg_share = get_package_share_directory('khepera4_description')
    worlds_pkg_share = get_package_share_directory('factory_worlds')

    xacro_path = os.path.join(desc_pkg_share, 'urdf', 'khepera4.urdf.xacro')
    roadmap_path = os.path.join(worlds_pkg_share, 'maps', 'layout_a_roadmap.json')

    # Load dock locations from roadmap if available
    dock_poses = []
    if os.path.exists(roadmap_path):
        with open(roadmap_path, 'r') as f:
            rm = json.load(f)
            for k in sorted(rm.get('nodes', {}).keys()):
                if k.startswith('dock_'):
                    dock_poses.append(rm['nodes'][k]['pos'])

    # Default fallback dock positions if JSON not read
    if not dock_poses:
        dock_poses = [[7.2, 1.2 + 0.6 * i] for i in range(10)]

    num_robots_str = LaunchConfiguration('num_robots').perform(context)
    num_robots = int(num_robots_str)

    # Color palette for swarm identification
    colors = [
        "0.10 0.45 0.90",  # Blue
        "0.95 0.55 0.10",  # Orange
        "0.10 0.85 0.35",  # Green
        "0.85 0.15 0.25",  # Red
        "0.70 0.20 0.85",  # Purple
        "0.10 0.80 0.80",  # Cyan
        "0.90 0.85 0.10",  # Yellow
        "0.60 0.60 0.60"   # Gray
    ]

    spawn_nodes = []
    bridge_topics = [
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
        '/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V'
    ]

    for i in range(num_robots):
        name = f"robot_{i}"
        dock_idx = i % len(dock_poses)
        x_pos, y_pos = dock_poses[dock_idx]
        yaw = 3.14159  # Facing West into the factory floor
        color = colors[i % len(colors)]

        desc = generate_robot_description(xacro_path, name, role="base_link", color_rgb=color)

        # 1. Robot State Publisher in robot namespace
        rsp_node = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            namespace=name,
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'robot_description': desc,
                'frame_prefix': f'{name}/'
            }]
        )

        # 2. Gazebo Model Spawner
        spawn_node = Node(
            package='ros_gz_sim',
            executable='create',
            name=f'spawn_{name}',
            output='screen',
            arguments=[
                '-name', name,
                '-string', desc,
                '-x', str(x_pos),
                '-y', str(y_pos),
                '-z', '0.015',
                '-Y', str(yaw)
            ]
        )

        # 3. Static TF connecting global /map to robot_i/odom at dock spawn pose
        static_tf = Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name=f'map_to_{name}_odom',
            arguments=[
                '--x', str(x_pos),
                '--y', str(y_pos),
                '--z', '0.0',
                '--yaw', str(yaw),
                '--pitch', '0.0',
                '--roll', '0.0',
                '--frame-id', 'map',
                '--child-frame-id', f'{name}/odom'
            ]
        )

        # 4. Tier 1 Safety Thin Client (Watchdog + Bumper)
        thin_client_node = Node(
            package='khepera4_thin_client',
            executable='thin_client_node',
            name='khepera4_thin_client',
            namespace=name,
            output='screen',
            parameters=[{
                'use_sim_time': True,
                'watchdog_timeout_ms': 200.0,
                'bumper_threshold_m': 0.05
            }]
        )

        spawn_nodes.extend([rsp_node, spawn_node, static_tf, thin_client_node])

        # Topics to bridge with Gazebo Harmonic
        bridge_topics.extend([
            f'/{name}/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            f'/{name}/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
            f'/{name}/joint_states@sensor_msgs/msg/JointState[gz.msgs.Model',
            f'/{name}/imu/data@sensor_msgs/msg/Imu[gz.msgs.IMU',
            f'/{name}/ir_0/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            f'/{name}/ir_7/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan'
        ])

    # Parameter Bridge
    multi_bridge_node = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='multi_robot_parameter_bridge',
        arguments=bridge_topics,
        output='screen'
    )

    return [multi_bridge_node] + spawn_nodes

def generate_launch_description():
    desc_pkg_share = get_package_share_directory('khepera4_description')
    worlds_pkg_share = get_package_share_directory('factory_worlds')

    default_world_path = os.path.join(worlds_pkg_share, 'worlds', 'factory_layout_a.sdf')

    gz_resource_path = os.environ.get('GZ_SIM_RESOURCE_PATH', '')
    combined_resource_path = f"{os.path.dirname(desc_pkg_share)}:{desc_pkg_share}:{worlds_pkg_share}:{gz_resource_path}"
    set_gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=combined_resource_path
    )

    num_robots_arg = DeclareLaunchArgument(
        'num_robots',
        default_value='5',
        description='Dynamic number of Khepera IV robots to spawn (default: 5)'
    )

    world_arg = DeclareLaunchArgument(
        'world',
        default_value=default_world_path,
        description='Path to factory world SDF file'
    )

    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo Harmonic in headless mode'
    )

    start_gazebo_gui = ExecuteProcess(
        cmd=['gz', 'sim', '-r', LaunchConfiguration('world')],
        output='screen',
        condition=UnlessCondition(LaunchConfiguration('headless'))
    )

    start_gazebo_headless = ExecuteProcess(
        cmd=['gz', 'sim', '-s', '-r', LaunchConfiguration('world')],
        output='screen',
        condition=IfCondition(LaunchConfiguration('headless'))
    )

    return LaunchDescription([
        set_gz_resource_path,
        num_robots_arg,
        world_arg,
        headless_arg,
        start_gazebo_gui,
        start_gazebo_headless,
        OpaqueFunction(function=launch_setup)
    ])
