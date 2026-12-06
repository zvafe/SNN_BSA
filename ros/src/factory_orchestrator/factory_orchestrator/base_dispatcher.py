"""
Base Dispatcher Node for AMR Swarm Orchestration.
Handles robot state tracking, odometry distance integration, dwell times,
MES event coordination, and KPI logging.
"""

import os
import json
import time
import math
from typing import Dict, List, Tuple, Optional

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from ament_index_python.packages import get_package_share_directory

from factory_traffic_manager.roadmap import Roadmap
from factory_mes_sim.cargo_manifest import CargoManifest

def generate_20_order_stress_test() -> List[dict]:
    """
    Standardized 20-order stress test for Primary Tobacco Factory AMR Swarms.
    BOM Breakdown:
    - 8 Virginia (4 to primary_line_1, 4 to primary_line_2, alternating bays a1 and a2)
    - 4 Burley (to primary_line_1)
    - 4 Oriental (to primary_line_2)
    - 4 Casing (2 to primary_line_1, 2 to primary_line_2)
    """
    orders = []
    # Interleaved sequence representing bursty factory intake demand
    sequence = [
        ('virginia', 'bay_virginia_a1', 'primary_line_1'),
        ('burley',   'bay_burley_b1',   'primary_line_1'),
        ('casing',   'bay_casing_d1',   'primary_line_1'),
        ('virginia', 'bay_virginia_a2', 'primary_line_2'),
        ('oriental', 'bay_oriental_c1', 'primary_line_2'),
        ('casing',   'bay_casing_d1',   'primary_line_2'),
        ('virginia', 'bay_virginia_a1', 'primary_line_1'),
        ('burley',   'bay_burley_b1',   'primary_line_1'),
        ('virginia', 'bay_virginia_a2', 'primary_line_2'),
        ('oriental', 'bay_oriental_c1', 'primary_line_2'),
        ('casing',   'bay_casing_d1',   'primary_line_1'),
        ('virginia', 'bay_virginia_a1', 'primary_line_1'),
        ('burley',   'bay_burley_b1',   'primary_line_1'),
        ('virginia', 'bay_virginia_a2', 'primary_line_2'),
        ('oriental', 'bay_oriental_c1', 'primary_line_2'),
        ('casing',   'bay_casing_d1',   'primary_line_2'),
        ('virginia', 'bay_virginia_a1', 'primary_line_1'),
        ('burley',   'bay_burley_b1',   'primary_line_1'),
        ('virginia', 'bay_virginia_a2', 'primary_line_2'),
        ('oriental', 'bay_oriental_c1', 'primary_line_2'),
    ]

    for idx, (ing, bay, line) in enumerate(sequence):
        orders.append({
            'order_id': f"ord_{idx+1:02d}",
            'ingredient': ing,
            'source_bay': bay,
            'target_intake': line,
            'qty': 1
        })
    return orders

class BaseDispatcher(Node):
    def __init__(self, node_name: str):
        super().__init__(node_name)

        self.declare_parameter('num_robots', 5)
        self.declare_parameter('benchmark_mode', True)
        self.num_robots = int(self.get_parameter('num_robots').value)
        self.benchmark_mode = bool(self.get_parameter('benchmark_mode').value)

        worlds_pkg = get_package_share_directory('factory_worlds')
        roadmap_file = os.path.join(worlds_pkg, 'maps', 'layout_a_roadmap.json')
        self.roadmap = Roadmap(roadmap_file)

        # Robot states: name -> state dict
        self.robots = {}
        for i in range(self.num_robots):
            name = f"robot_{i}"
            dock_name = f"dock_{i % 6}"
            dock_pos = self.roadmap.nodes.get(dock_name, {}).get("pos", [7.2, 1.2 + 0.6 * i])
            self.robots[name] = {
                'name': name,
                'state': 'IDLE',
                'pos': tuple(dock_pos),
                'last_pos': tuple(dock_pos),
                'total_distance': 0.0,
                'active_order': None,
                'dock': dock_name,
                'dwell_until': 0.0,
                'manifest': CargoManifest(max_capacity=1)
            }

            self.create_subscription(
                Odometry,
                f"/{name}/odom",
                lambda msg, n=name: self.odom_callback(msg, n),
                10
            )

        # Communication with Traffic Manager
        self.dispatch_pub = self.create_publisher(String, "/traffic/dispatch_goal", 10)
        self.create_subscription(String, "/traffic/robot_status", self.traffic_status_callback, 10)

        # Communication with MES Simulation
        self.cargo_pub = self.create_publisher(String, "/fleet/robot_cargo", 10)
        self.pickup_pub = self.create_publisher(String, "/mes/pickup_event", 10)
        self.delivery_pub = self.create_publisher(String, "/mes/delivery_event", 10)
        self.create_subscription(String, "/mes/line_status", self.line_status_callback, 10)

        # Dynamic batch injection from Dashboard UI
        self.create_subscription(String, "/traffic/inject_orders", self.inject_orders_callback, 10)

        # Pending task orders
        self.pending_orders: List[dict] = generate_20_order_stress_test()
        self.total_orders = len(self.pending_orders)
        self.completed_orders = 0

        # KPI Metrics
        self.start_time = time.time()
        self.end_time: Optional[float] = None
        self.dispatch_latencies: List[float] = []
        self.starvation_time = 0.0
        self.kpis_reported = False

        # Periodic Dispatcher Loop (5 Hz)
        self.timer = self.create_timer(0.2, self.dispatcher_step)
        self.get_logger().info(f"[{node_name}] initialized for {self.num_robots} robots with {self.total_orders} stress test orders.")

    def odom_callback(self, msg: Odometry, name: str):
        p = msg.pose.pose.position
        if name in self.robots:
            dock_pos = self.roadmap.nodes.get(self.robots[name]['dock'], {}).get("pos", [7.2, 1.2])
            map_x = dock_pos[0] - p.x
            map_y = dock_pos[1] - p.y
            curr_pos = (map_x, map_y)

            # Integrate distance traveled
            last_pos = self.robots[name]['last_pos']
            dist = math.hypot(curr_pos[0] - last_pos[0], curr_pos[1] - last_pos[1])
            # Filter noise and large jumps
            if 0.001 < dist < 1.0:
                self.robots[name]['total_distance'] += dist
            self.robots[name]['last_pos'] = curr_pos
            self.robots[name]['pos'] = curr_pos

    def line_status_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            total_starve = 0.0
            for line_id, line_data in data.items():
                total_starve += line_data.get('starvation_time', 0.0)
            self.starvation_time = total_starve
        except Exception:
            pass

    def inject_orders_callback(self, msg: String):
        try:
            orders = json.loads(msg.data)
            self.pending_orders.extend(orders)
            self.total_orders += len(orders)
            self.kpis_reported = False
            self.get_logger().info(f"*** INJECTED {len(orders)} BATCH ORDERS! Total in queue: {len(self.pending_orders)} ***")
            # Immediately schedule idle robots
            self.dispatcher_step()
        except Exception as e:
            self.get_logger().error(f"Error parsing injected orders: {e}")

    def traffic_status_callback(self, msg: String):
        try:
            parts = msg.data.split(":")
            if len(parts) >= 3 and parts[1] == "ARRIVED":
                name = parts[0]
                node = parts[2]
                self.handle_arrival(name, node)
        except Exception as e:
            self.get_logger().error(f"Error handling traffic status: {e}")

    def handle_arrival(self, name: str, node: str):
        rob = self.robots.get(name)
        if not rob:
            return

        now = time.time()
        order = rob['active_order']

        if rob['state'] == 'MOVING_TO_BAY' and order and node == order['source_bay']:
            # Start loading dwell (2.0s dwell time)
            rob['state'] = 'LOADING'
            rob['dwell_until'] = now + 2.0
            self.get_logger().info(f"[{name}] Arrived at {node}. Loading {order['ingredient']} (dwell 2.0s)...")

        elif rob['state'] == 'MOVING_TO_INTAKE' and order and node == order['target_intake']:
            # Start unloading dwell (1.5s dwell time)
            rob['state'] = 'UNLOADING'
            rob['dwell_until'] = now + 1.5
            self.get_logger().info(f"[{name}] Arrived at {node}. Unloading {order['ingredient']} (dwell 1.5s)...")

        elif rob['state'] == 'RETURNING_TO_DOCK' and (node == rob['dock'] or node.startswith('dock_')):
            rob['state'] = 'IDLE'
            rob['active_order'] = None
            self.roadmap.release_all_for_robot(name)
            self.get_logger().info(f"[{name}] Returned to {node}. Now IDLE.")
            # Immediately assign next queued task if pending
            self.dispatcher_step()

    def dispatcher_step(self):
        now = time.time()

        # 1. Process loading / unloading dwell timers
        for name, rob in self.robots.items():
            order = rob['active_order']
            if rob['state'] == 'LOADING' and now >= rob['dwell_until']:
                # Finished loading -> load into manifest & dispatch to intake
                rob['manifest'].load(order['ingredient'], order['qty'])
                rob['state'] = 'MOVING_TO_INTAKE'

                # Notify MES of pickup event
                p_msg = String()
                p_msg.data = json.dumps({'order_id': order['order_id'], 'robot': name, 'bay': order['source_bay']})
                self.pickup_pub.publish(p_msg)

                # Publish cargo for RViz markers
                self.publish_robot_cargo(name, rob['manifest'].cargo)

                # Dispatch to intake spur
                self.send_dispatch(name, order['target_intake'])
                self.get_logger().info(f"[{name}] Loading complete. Dispatched to {order['target_intake']}")

            elif rob['state'] == 'UNLOADING' and now >= rob['dwell_until']:
                # Finished unloading -> deliver to MES & return to dock
                rob['manifest'].unload(order['ingredient'], order['qty'])
                rob['state'] = 'RETURNING_TO_DOCK'
                self.completed_orders += 1

                # Notify MES of delivery event
                d_msg = String()
                d_msg.data = json.dumps({
                    'robot': name,
                    'line': order['target_intake'],
                    'ingredient': order['ingredient'],
                    'qty': order['qty']
                })
                self.delivery_pub.publish(d_msg)

                # Update cargo visualization
                self.publish_robot_cargo(name, rob['manifest'].cargo)

                self.get_logger().info(f"[{name}] Delivered {order['ingredient']} to {order['target_intake']}! Completed {self.completed_orders}/{self.total_orders} orders.")
                self.send_dispatch(name, rob['dock'])

        # 2. Check for benchmark completion & enforce dock return when queue empty
        if not self.pending_orders:
            for name, rob in self.robots.items():
                if rob['state'] == 'IDLE':
                    dock_pos = self.roadmap.nodes.get(rob['dock'], {}).get("pos", [7.2, 1.2])
                    dist_to_dock = math.hypot(rob['pos'][0] - dock_pos[0], rob['pos'][1] - dock_pos[1])
                    if dist_to_dock > 0.35:
                        rob['state'] = 'RETURNING_TO_DOCK'
                        self.send_dispatch(name, rob['dock'])
                        self.get_logger().info(f"[{name}] Idle away from dock ({dist_to_dock:.2f}m). Returning to {rob['dock']}.")

            if all(r['state'] == 'IDLE' for r in self.robots.values()):
                if self.completed_orders >= self.total_orders and not self.kpis_reported:
                    self.report_kpis()
                return

        # 3. Collect idle robots and pending tasks
        idle_robots = [name for name, r in self.robots.items() if r['state'] == 'IDLE']
        if not idle_robots or not self.pending_orders:
            return

        # 4. Invoke concrete policy solve_dispatch
        t_start = time.perf_counter()
        assignments = self.solve_dispatch(idle_robots, self.pending_orders)
        t_solve_ms = (time.perf_counter() - t_start) * 1000.0
        self.dispatch_latencies.append(t_solve_ms)

        # 5. Apply assignments
        for robot_name, order in assignments:
            if order in self.pending_orders:
                self.pending_orders.remove(order)
                rob = self.robots[robot_name]
                rob['state'] = 'MOVING_TO_BAY'
                rob['active_order'] = order
                self.send_dispatch(robot_name, order['source_bay'])
                self.get_logger().info(f"Dispatched {robot_name} -> {order['source_bay']} for {order['order_id']} ({order['ingredient']})")

    def publish_robot_cargo(self, robot_name: str, cargo_dict: dict):
        msg = String()
        msg.data = json.dumps({'robot': robot_name, 'cargo': cargo_dict})
        self.cargo_pub.publish(msg)

    def send_dispatch(self, robot_name: str, goal_node: str):
        msg = String()
        msg.data = f"{robot_name}:{goal_node}"
        self.dispatch_pub.publish(msg)

    def report_kpis(self):
        self.kpis_reported = True
        self.end_time = time.time()
        makespan = self.end_time - self.start_time
        total_fleet_dist = sum(r['total_distance'] for r in self.robots.values())
        mean_latency = sum(self.dispatch_latencies) / len(self.dispatch_latencies) if self.dispatch_latencies else 0.0
        sorted_latencies = sorted(self.dispatch_latencies)
        p95_idx = int(0.95 * len(sorted_latencies)) if sorted_latencies else 0
        p95_latency = sorted_latencies[p95_idx] if sorted_latencies else 0.0

        kpi_report = {
            'dispatcher': self.get_name(),
            'makespan_s': round(makespan, 2),
            'starvation_time_s': round(self.starvation_time, 2),
            'fleet_distance_m': round(total_fleet_dist, 2),
            'completed_orders': self.completed_orders,
            'total_orders': self.total_orders,
            'mean_dispatch_latency_ms': round(mean_latency, 3),
            'p95_dispatch_latency_ms': round(p95_latency, 3)
        }

        self.get_logger().info("=" * 60)
        self.get_logger().info(f"*** BENCHMARK COMPLETE: {self.get_name()} ***")
        self.get_logger().info(f"  Makespan:               {kpi_report['makespan_s']:.2f} s")
        self.get_logger().info(f"  Starvation Time:        {kpi_report['starvation_time_s']:.2f} s")
        self.get_logger().info(f"  Total Fleet Distance:   {kpi_report['fleet_distance_m']:.2f} m")
        self.get_logger().info(f"  Completed Orders:       {kpi_report['completed_orders']}/{kpi_report['total_orders']}")
        self.get_logger().info(f"  Dispatch Latency (Mean):{kpi_report['mean_dispatch_latency_ms']:.3f} ms")
        self.get_logger().info(f"  Dispatch Latency (P95): {kpi_report['p95_dispatch_latency_ms']:.3f} ms")
        self.get_logger().info("=" * 60)

        # Save KPI result to disk
        out_dir = os.path.expanduser('~/Desktop/factory_ws/benchmarks')
        os.makedirs(out_dir, exist_ok=True)
        out_file = os.path.join(out_dir, f"{self.get_name()}_kpis.json")
        with open(out_file, 'w') as f:
            json.dump(kpi_report, f, indent=2)
        self.get_logger().info(f"Saved benchmark KPI results to {out_file}")

    def solve_dispatch(self, idle_robots: List[str], pending_orders: List[dict]) -> List[Tuple[str, dict]]:
        raise NotImplementedError("Subclasses must implement solve_dispatch")
