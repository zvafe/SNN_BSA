import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    desc_pkg = get_package_share_directory('khepera4_description')
    
    num_robots_arg = DeclareLaunchArgument(
        'num_robots',
        default_value='5',
        description='Number of Khepera IV robots in swarm'
    )

    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo in headless mode'
    )

    # 1. Base simulation & dynamic spawner launch
    base_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(desc_pkg, 'launch', 'factory_poc.launch.py')
        ),
        launch_arguments={
            'num_robots': LaunchConfiguration('num_robots'),
            'headless': LaunchConfiguration('headless')
        }.items()
    )

    # 2. Tier 2 Centralized Traffic Manager Node
    traffic_manager_node = Node(
        package='factory_traffic_manager',
        executable='traffic_manager_node',
        name='factory_traffic_manager',
        output='screen',
        parameters=[{
            'num_robots': LaunchConfiguration('num_robots')
        }]
    )

    # 3. Tier 3 Greedy Baseline Dispatcher Node
    greedy_dispatcher_node = Node(
        package='factory_orchestrator',
        executable='greedy_dispatcher',
        name='greedy_dispatcher',
        output='screen',
        parameters=[{
            'num_robots': LaunchConfiguration('num_robots')
        }]
    )

    # 4. Rosbridge WebSocket Server for ROS MCP Client connection
    rosbridge_node = Node(
        package='rosbridge_server',
        executable='rosbridge_websocket',
        name='rosbridge_websocket',
        output='screen',
        parameters=[{
            'port': 9090,
            'address': '0.0.0.0',
            'use_compression': False,
            'max_message_size': 10000000,
            'send_action_goals_in_new_thread': True,
            'call_services_in_new_thread': True,
            'default_call_service_timeout': 5.0,
        }]
    )

    # 5. Rosapi Node providing ROS graph metadata services for MCP clients
    rosapi_node = Node(
        package='rosapi',
        executable='rosapi_node',
        name='rosapi',
        output='screen'
    )

    # 6. MES Simulation Node (Buffer depletion, inventory tracking, cargo markers)
    mes_sim_node = Node(
        package='factory_mes_sim',
        executable='mes_sim_node',
        name='mes_sim_node',
        output='screen'
    )

    # 7. Terminal Bridge Node for Rune UI Dashboard
    terminal_bridge_node = Node(
        package='factory_orchestrator',
        executable='terminal_bridge',
        name='terminal_bridge',
        output='screen',
        parameters=[{
            'num_robots': LaunchConfiguration('num_robots')
        }]
    )

    return LaunchDescription([
        num_robots_arg,
        headless_arg,
        base_sim,
        traffic_manager_node,
        greedy_dispatcher_node,
        mes_sim_node,
        terminal_bridge_node,
        rosbridge_node,
        rosapi_node
    ])
