import os
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String
from ament_index_python.packages import get_package_share_directory

from factory_traffic_manager.roadmap import Roadmap
from factory_traffic_manager.tracker import PurePursuitTracker

class TrafficManagerNode(Node):
    def __init__(self):
        super().__init__('factory_traffic_manager')

        self.declare_parameter('num_robots', 5)
        self.declare_parameter('roadmap_file', '')

        self.num_robots = int(self.get_parameter('num_robots').value)
        roadmap_file = str(self.get_parameter('roadmap_file').value)

        if not roadmap_file:
            worlds_pkg = get_package_share_directory('factory_worlds')
            roadmap_file = os.path.join(worlds_pkg, 'maps', 'layout_a_roadmap.json')

        self.roadmap = Roadmap(roadmap_file)
        self.tracker = PurePursuitTracker()

        self.spawn_poses = {}
        self.robot_poses = {}   # name -> (x, y, yaw) in map frame
        self.robot_goals = {}   # name -> goal_node
        self.robot_paths = {}   # name -> list of [x, y]
        self.robot_subs = {}
        self.robot_pubs = {}
        self.pending_requests = {}  # robot_name -> goal_node
        self.departing_spurs = {}   # robot_name -> spur_node

        # Set up per-robot subscribers and publishers
        for i in range(self.num_robots):
            name = f"robot_{i}"
            dock_name = f"dock_{i % 6}"
            if dock_name in self.roadmap.nodes:
                dpos = self.roadmap.nodes[dock_name]["pos"]
                self.spawn_poses[name] = (dpos[0], dpos[1], math.pi)
            else:
                self.spawn_poses[name] = (7.2, 1.2 + 0.6 * i, math.pi)

            self.robot_poses[name] = self.spawn_poses[name]
            self.robot_goals[name] = None
            self.robot_paths[name] = []

            # Subscribe to odometry
            self.robot_subs[name] = self.create_subscription(
                Odometry,
                f"/{name}/odom",
                lambda msg, n=name: self.odom_callback(msg, n),
                10
            )

            # Publish to safe cmd_vel_in (checked by thin client)
            self.robot_pubs[name] = self.create_publisher(
                Twist,
                f"/{name}/cmd_vel_in",
                10
            )

        # Topic for task dispatcher commands: format "robot_name:target_node"
        self.cmd_sub = self.create_subscription(
            String,
            "/traffic/dispatch_goal",
            self.dispatch_goal_callback,
            10
        )

        # Status publisher: format "robot_name:STATUS:node" (e.g. ARRIVED, MOVING)
        self.status_pub = self.create_publisher(String, "/traffic/robot_status", 10)
        self.poses_pub = self.create_publisher(String, "/traffic/robot_poses", 10)

        # 20 Hz control loop
        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info(f"Traffic Manager active for {self.num_robots} robots with roadmap: {roadmap_file}")

    def odom_callback(self, msg: Odometry, robot_name: str):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        odom_yaw = math.atan2(siny_cosp, cosy_cosp)

        # Transform from robot local odom frame to global map frame
        sx, sy, syaw = self.spawn_poses.get(robot_name, (0.0, 0.0, 0.0))
        cos_s = math.cos(syaw)
        sin_s = math.sin(syaw)

        map_x = sx + p.x * cos_s - p.y * sin_s
        map_y = sy + p.x * sin_s + p.y * cos_s
        map_yaw = self.tracker.normalize_angle(syaw + odom_yaw)

        self.robot_poses[robot_name] = (map_x, map_y, map_yaw)

    def dispatch_goal_callback(self, msg: String):
        try:
            parts = msg.data.split(":")
            robot_name = parts[0]
            goal_node = parts[1]
            if robot_name not in self.robot_poses or goal_node not in self.roadmap.nodes:
                self.get_logger().warn(f"Invalid dispatch command: {msg.data}")
                return

            curr_pos = self.robot_poses[robot_name][:2]
            start_node, _ = self.roadmap.find_nearest_node(curr_pos)

            # If robot is departing from a previously locked spur, register for deferred release
            curr_nearest, dist_to_nearest = self.roadmap.find_nearest_node(curr_pos)
            if curr_nearest in self.roadmap.spur_nodes and curr_nearest != goal_node:
                if dist_to_nearest > 0.40:
                    self.roadmap.release_lock(curr_nearest, robot_name)
                    if robot_name in self.departing_spurs:
                        del self.departing_spurs[robot_name]
                else:
                    self.departing_spurs[robot_name] = curr_nearest

            # Acquire lock on destination spur if applicable
            if goal_node in self.roadmap.spur_nodes:
                if not self.roadmap.acquire_lock(goal_node, robot_name):
                    self.pending_requests[robot_name] = goal_node
                    self.get_logger().info(f"[{robot_name}] Spur {goal_node} currently locked. Queued request.")
                    return

            if robot_name in self.pending_requests:
                del self.pending_requests[robot_name]

            path_nodes, _ = self.roadmap.shortest_path(start_node, goal_node, reserved_by=robot_name)
            if not path_nodes:
                self.get_logger().warn(f"No valid path from {start_node} to {goal_node} for {robot_name}")
                return

            self.robot_goals[robot_name] = goal_node
            self.robot_paths[robot_name] = [self.roadmap.get_node_pos(n) for n in path_nodes]
            self.get_logger().info(f"Dispatched {robot_name} -> {goal_node} via {len(path_nodes)} waypoints")

        except Exception as e:
            self.get_logger().error(f"Error parsing dispatch goal: {e}")

    def control_loop(self):
        # 1. Release spur locks for robots that have safely cleared their departing spur (> 0.40m)
        for rname, spur_node in list(self.departing_spurs.items()):
            cpos = self.robot_poses[rname][:2]
            spur_pos = self.roadmap.get_node_pos(spur_node)
            dist_to_spur = math.hypot(cpos[0] - spur_pos[0], cpos[1] - spur_pos[1])
            if dist_to_spur > 0.40:
                self.roadmap.release_lock(spur_node, rname)
                del self.departing_spurs[rname]
                self.get_logger().info(f"[{rname}] Cleared spur {spur_node} ({dist_to_spur:.2f}m). Spur lock released.")

        # 2. Process any pending requests that were waiting for a spur lock to release
        for rname, gnode in list(self.pending_requests.items()):
            if self.roadmap.acquire_lock(gnode, rname):
                del self.pending_requests[rname]
                cpos = self.robot_poses[rname][:2]
                snode, _ = self.roadmap.find_nearest_node(cpos)
                pnodes, _ = self.roadmap.shortest_path(snode, gnode, reserved_by=rname)
                if pnodes:
                    self.robot_goals[rname] = gnode
                    self.robot_paths[rname] = [self.roadmap.get_node_pos(n) for n in pnodes]
                    self.get_logger().info(f"Spur {gnode} unlocked! Dispatched waiting {rname} via {len(pnodes)} waypoints")

        for name in list(self.robot_poses.keys()):
            path = self.robot_paths.get(name, [])
            if not path:
                continue

            x, y, yaw = self.robot_poses[name]
            v, w, reached = self.tracker.step((x, y), yaw, path, robot_name=name)

            cmd = Twist()
            cmd.linear.x = float(v)
            cmd.angular.z = float(w)
            self.robot_pubs[name].publish(cmd)

            if reached:
                goal_node = self.robot_goals[name]
                self.robot_paths[name] = []
                self.robot_goals[name] = None
                
                # Zero out velocity
                stop_cmd = Twist()
                self.robot_pubs[name].publish(stop_cmd)

                # Report arrival
                status_msg = String()
                status_msg.data = f"{name}:ARRIVED:{goal_node}"
                self.status_pub.publish(status_msg)
                self.get_logger().info(f"{name} reached destination: {goal_node}")

def main(args=None):
    rclpy.init(args=args)
    node = TrafficManagerNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
