"""
Terminal Bridge Node for Rune Factory AMR Dashboard.
Aggregates robot states, thinking/rationale, MES buffers, and listens for batch commands.
Writes atomic JSON snapshots to /tmp/factory_state.json and reads /tmp/factory_cmd.json.
"""

import os
import json
import time
import math
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from ament_index_python.packages import get_package_share_directory

from factory_traffic_manager.roadmap import Roadmap
from factory_orchestrator.base_dispatcher import generate_20_order_stress_test

STATE_FILE = "/tmp/factory_state.json"
CMD_FILE = "/tmp/factory_cmd.json"

class TerminalBridgeNode(Node):
    def __init__(self):
        super().__init__('terminal_bridge')

        self.declare_parameter('num_robots', 5)
        self.num_robots = int(self.get_parameter('num_robots').value)

        worlds_pkg = get_package_share_directory('factory_worlds')
        roadmap_file = os.path.join(worlds_pkg, 'maps', 'layout_a_roadmap.json')
        self.roadmap = Roadmap(roadmap_file)

        # Robot Telemetry
        self.robots = {}
        for i in range(self.num_robots):
            name = f"robot_{i}"
            dock_name = f"dock_{i % 6}"
            dock_pos = self.roadmap.nodes.get(dock_name, {}).get("pos", [7.2, 1.2 + 0.6 * i])
            self.robots[name] = {
                'id': i,
                'name': name,
                'state': 'IDLE',
                'dock': dock_name,
                'pos': tuple(dock_pos),
                'last_pos': tuple(dock_pos),
                'distance': 0.0,
                'target': 'dock_0',
                'thinking': 'Idle in berth. Awaiting warehouse task.',
                'cargo': 'None',
                'dwell_sec': 0.0
            }

            self.create_subscription(
                Odometry,
                f"/{name}/odom",
                lambda msg, n=name: self.odom_callback(msg, n),
                10
            )

        # Factory & MES State
        self.lines = {
            'primary_line_1': {'buffers': {'virginia': 5.0, 'burley': 5.0, 'casing': 5.0}, 'starving': False},
            'primary_line_2': {'buffers': {'virginia': 5.0, 'oriental': 5.0, 'casing': 5.0}, 'starving': False}
        }
        self.starvation_time = 0.0
        self.active_algorithm = "Greedy Nearest-Robot"
        self.completed_orders = 0
        self.total_orders = 20
        self.recent_events = ["Factory AMRs online and ready."]
        self.start_time = time.time()

        # Subscribers
        self.create_subscription(String, "/traffic/robot_status", self.traffic_status_callback, 10)
        self.create_subscription(String, "/mes/line_status", self.line_status_callback, 10)
        self.create_subscription(String, "/fleet/robot_cargo", self.cargo_callback, 10)
        self.create_subscription(String, "/traffic/dispatch_goal", self.dispatch_goal_callback, 10)
        self.create_subscription(String, "/mes/pickup_event", self.pickup_event_callback, 10)
        self.create_subscription(String, "/mes/delivery_event", self.delivery_event_callback, 10)

        # Command Publisher to Dispatcher
        self.dispatch_cmd_pub = self.create_publisher(String, "/traffic/dispatch_goal", 10)
        self.inject_pub = self.create_publisher(String, "/traffic/inject_orders", 10)
        self.order_counter = 20

        # Bridge loop at 10 Hz
        self.timer = self.create_timer(0.1, self.bridge_step)
        self.get_logger().info(f"Terminal Bridge Node initialized. Writing state to {STATE_FILE}")

    def odom_callback(self, msg: Odometry, name: str):
        p = msg.pose.pose.position
        if name in self.robots:
            dock_pos = self.roadmap.nodes.get(self.robots[name]['dock'], {}).get("pos", [7.2, 1.2])
            map_x = dock_pos[0] - p.x
            map_y = dock_pos[1] - p.y
            curr_pos = (map_x, map_y)

            last_pos = self.robots[name]['last_pos']
            dist = math.hypot(curr_pos[0] - last_pos[0], curr_pos[1] - last_pos[1])
            if 0.001 < dist < 1.0:
                self.robots[name]['distance'] += dist
            self.robots[name]['last_pos'] = curr_pos
            self.robots[name]['pos'] = curr_pos

    def traffic_status_callback(self, msg: String):
        try:
            parts = msg.data.split(":")
            if len(parts) >= 3 and parts[1] == "ARRIVED":
                name = parts[0]
                node = parts[2]
                if name in self.robots:
                    rob = self.robots[name]
                    if node.startswith('bay_'):
                        rob['state'] = 'LOADING'
                        rob['thinking'] = f"Arrived at {node}. Loading ingredient pallet (2.0s dwell)."
                    elif node.startswith('primary_line_'):
                        rob['state'] = 'UNLOADING'
                        rob['thinking'] = f"Arrived at {node}. Unloading into primary line hopper (1.5s dwell)."
                    elif node.startswith('dock_'):
                        rob['state'] = 'IDLE'
                        rob['thinking'] = f"Returned to {node}. Awaiting next batch assignment."

                    event_str = f"[{time.strftime('%H:%M:%S')}] {name} arrived at {node}"
                    self.recent_events.insert(0, event_str)
                    self.recent_events = self.recent_events[:15]
        except Exception:
            pass

    def pickup_event_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            robot = data.get('robot', 'robot')
            bay = data.get('bay', '')
            event_str = f"[{time.strftime('%H:%M:%S')}] {robot} loaded pallet at {bay}"
            self.recent_events.insert(0, event_str)
            self.recent_events = self.recent_events[:15]
        except Exception:
            pass

    def delivery_event_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            robot = data.get('robot', 'robot')
            line = data.get('line', '')
            ing = data.get('ingredient', '')
            self.completed_orders += 1
            event_str = f"[{time.strftime('%H:%M:%S')}] {robot} delivered {ing} to {line}"
            self.recent_events.insert(0, event_str)
            self.recent_events = self.recent_events[:15]
        except Exception:
            pass

    def dispatch_goal_callback(self, msg: String):
        try:
            parts = msg.data.split(":")
            if len(parts) >= 2:
                name, goal = parts[0], parts[1]
                if name in self.robots:
                    rob = self.robots[name]
                    rob['target'] = goal
                    if goal.startswith('bay_'):
                        rob['state'] = 'MOVING_TO_BAY'
                        rob['thinking'] = f"Dispatched by {self.active_algorithm} to fetch cargo from {goal}."
                    elif goal.startswith('primary_line_'):
                        rob['state'] = 'MOVING_TO_INTAKE'
                        rob['thinking'] = f"Delivering manifest payload to {goal}."
                    elif goal.startswith('dock_'):
                        rob['state'] = 'RETURNING_TO_DOCK'
                        rob['thinking'] = f"Delivery complete. Returning to home berth {goal}."

                    event_str = f"[{time.strftime('%H:%M:%S')}] {name} dispatched -> {goal}"
                    self.recent_events.insert(0, event_str)
                    self.recent_events = self.recent_events[:15]
        except Exception:
            pass

    def line_status_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            tot_starve = 0.0
            for line_id, l_data in data.items():
                if line_id in self.lines:
                    self.lines[line_id]['buffers'] = l_data.get('buffers', {})
                    self.lines[line_id]['starving'] = l_data.get('starving', False)
                tot_starve += l_data.get('starvation_time', 0.0)
            self.starvation_time = tot_starve
        except Exception:
            pass

    def cargo_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            name = data.get('robot')
            cargo = data.get('cargo', {})
            if name in self.robots:
                if cargo:
                    items = [f"{k}:{v}" for k, v in cargo.items()]
                    self.robots[name]['cargo'] = ", ".join(items)
                else:
                    self.robots[name]['cargo'] = "Empty"
        except Exception:
            pass

    def bridge_step(self):
        # 1. Check for incoming commands from Rune UI
        if os.path.exists(CMD_FILE):
            try:
                with open(CMD_FILE, 'r') as f:
                    cmd_data = json.load(f)
                os.remove(CMD_FILE)
                self.handle_ui_command(cmd_data)
            except Exception as e:
                self.get_logger().error(f"Error processing UI command: {e}")

        # 2. Dump atomic snapshot to STATE_FILE
        snapshot = {
            'timestamp': time.time(),
            'elapsed_sec': round(time.time() - self.start_time, 1),
            'active_algorithm': self.active_algorithm,
            'completed_orders': self.completed_orders,
            'total_orders': self.total_orders,
            'starvation_time_sec': round(self.starvation_time, 2),
            'total_fleet_dist_m': round(sum(r['distance'] for r in self.robots.values()), 2),
            'lines': self.lines,
            'robots': list(self.robots.values()),
            'recent_events': self.recent_events
        }

        tmp_path = STATE_FILE + ".tmp"
        try:
            with open(tmp_path, 'w') as f:
                json.dump(snapshot, f)
            os.replace(tmp_path, STATE_FILE)
        except Exception:
            pass

    def handle_ui_command(self, cmd_data: dict):
        cmd = cmd_data.get('cmd')
        self.get_logger().info(f"[UI COMMAND] Received: {cmd_data}")

        if cmd == 'switch_algorithm':
            alg = cmd_data.get('algorithm', 'Greedy')
            self.active_algorithm = alg
            self.recent_events.insert(0, f"[{time.strftime('%H:%M:%S')}] Switched policy to {alg}")

        elif cmd == 'inject_batch':
            b_type = cmd_data.get('type', 'burst')
            count = 5 if b_type == 'burst' else 20
            
            pool = [
                ('virginia', 'bay_virginia_a1', 'primary_line_1'),
                ('burley',   'bay_burley_b1',   'primary_line_1'),
                ('casing',   'bay_casing_d1',   'primary_line_1'),
                ('virginia', 'bay_virginia_a2', 'primary_line_2'),
                ('oriental', 'bay_oriental_c1', 'primary_line_2'),
                ('casing',   'bay_casing_d1',   'primary_line_2'),
            ]
            new_orders = []
            for i in range(count):
                self.order_counter += 1
                ing, bay, line = pool[(self.order_counter - 1) % len(pool)]
                new_orders.append({
                    'order_id': f"ord_{self.order_counter:03d}",
                    'ingredient': ing,
                    'source_bay': bay,
                    'target_intake': line,
                    'qty': 1
                })
            
            # Publish to active dispatcher
            inj_msg = String()
            inj_msg.data = json.dumps(new_orders)
            self.inject_pub.publish(inj_msg)
            
            self.total_orders += count
            self.recent_events.insert(0, f"[{time.strftime('%H:%M:%S')}] Injected {count}-order batch into dispatcher.")

        elif cmd == 'emergency_hold':
            self.recent_events.insert(0, f"[{time.strftime('%H:%M:%S')}] EMERGENCY HOLD TRIGGERED.")

def main(args=None):
    rclpy.init(args=args)
    node = TerminalBridgeNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
