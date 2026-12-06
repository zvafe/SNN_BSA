"""
MES Simulation Node for Primary Tobacco Factory AMR Coordination.
Tracks warehouse bay inventory, primary line buffer depletion, starvation time,
and publishes RViz2 cargo markers.
"""

import json
import time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from visualization_msgs.msg import MarkerArray

from factory_mes_sim.inventory import StorageInventory
from factory_mes_sim.intake_buffer import PrimaryLineBuffer
from factory_mes_sim.cargo_markers import create_cargo_marker_array

class MesSimNode(Node):
    def __init__(self):
        super().__init__('mes_sim_node')

        self.declare_parameter('drain_rate', 0.05)
        self.declare_parameter('initial_fill_ratio', 0.5)
        drain_rate = float(self.get_parameter('drain_rate').value)
        initial_ratio = float(self.get_parameter('initial_fill_ratio').value)

        # 1. Warehouse Storage Inventory
        self.inventory = StorageInventory(initial_stock=100)

        # 2. Primary Processing Lines
        # Primary Line 1: Virginia, Burley, Casing blend
        self.line1 = PrimaryLineBuffer(
            line_id='primary_line_1',
            recipe_ingredients=['virginia', 'burley', 'casing'],
            capacity_per_ingredient=10.0,
            initial_fill_ratio=initial_ratio,
            drain_rate_per_sec=drain_rate
        )

        # Primary Line 2: Virginia, Oriental, Casing blend
        self.line2 = PrimaryLineBuffer(
            line_id='primary_line_2',
            recipe_ingredients=['virginia', 'oriental', 'casing'],
            capacity_per_ingredient=10.0,
            initial_fill_ratio=initial_ratio,
            drain_rate_per_sec=drain_rate
        )
        self.lines = {'primary_line_1': self.line1, 'primary_line_2': self.line2}

        # 3. Robot cargo tracking for RViz markers: robot_name -> {'cargo': dict}
        self.robot_cargos = {}

        # 4. Publishers
        self.line_status_pub = self.create_publisher(String, '/mes/line_status', 10)
        self.inventory_pub = self.create_publisher(String, '/mes/inventory_status', 10)
        self.marker_pub = self.create_publisher(MarkerArray, '/fleet/cargo_markers', 10)
        self.task_order_pub = self.create_publisher(String, '/mes/orders', 10)

        # 5. Subscribers
        # Subscribes to cargo updates from orchestrator: '{"robot": "robot_0", "cargo": {"virginia": 1}}'
        self.create_subscription(String, '/fleet/robot_cargo', self.robot_cargo_callback, 10)
        # Subscribes to delivery arrivals: '{"robot": "robot_0", "line": "primary_line_1", "ingredient": "virginia", "qty": 1}'
        self.create_subscription(String, '/mes/delivery_event', self.delivery_callback, 10)
        # Subscribes to pickup events: '{"order_id": "ord_1", "robot": "robot_0", "bay": "bay_virginia_a1"}'
        self.create_subscription(String, '/mes/pickup_event', self.pickup_callback, 10)

        # 6. Periodic Simulation Loop (10 Hz)
        self.last_sim_time = time.time()
        self.timer = self.create_timer(0.1, self.sim_step)

        # 7. Order generation counter
        self.order_counter = 0

        self.get_logger().info("MES Simulation Node initialized (Drain rate: %.2f units/s)." % drain_rate)

    def robot_cargo_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            robot_name = data.get('robot')
            cargo = data.get('cargo', {})
            if robot_name:
                self.robot_cargos[robot_name] = {'cargo': cargo}
        except Exception as e:
            self.get_logger().error(f"Failed to parse robot cargo msg: {e}")

    def pickup_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            order_id = data.get('order_id')
            if order_id:
                res = self.inventory.commit_pickup(order_id)
                if res:
                    bay, ing, qty = res
                    self.get_logger().info(f"[MES] Confirmed pickup: {qty} unit(s) of '{ing}' from {bay} for order {order_id}")
        except Exception as e:
            self.get_logger().error(f"Failed to process pickup msg: {e}")

    def delivery_callback(self, msg: String):
        try:
            data = json.loads(msg.data)
            line_id = data.get('line')
            ingredient = data.get('ingredient')
            qty = float(data.get('qty', 1.0))
            if line_id in self.lines and ingredient:
                self.lines[line_id].receive_delivery(ingredient, qty)
                self.get_logger().info(f"[MES] Received delivery: {qty} unit(s) of '{ingredient}' at {line_id}")
        except Exception as e:
            self.get_logger().error(f"Failed to process delivery msg: {e}")

    def sim_step(self):
        now = time.time()
        dt = now - self.last_sim_time
        self.last_sim_time = now

        # Update primary line buffers
        for line in self.lines.values():
            line.step(dt)

        # Publish line statuses
        status_msg = String()
        status_data = {k: v.get_status() for k, v in self.lines.items()}
        status_msg.data = json.dumps(status_data)
        self.line_status_pub.publish(status_msg)

        # Publish inventory status
        inv_msg = String()
        inv_data = {
            bay: {
                'ingredient': d['ingredient'],
                'available': d['available'],
                'reserved': d['reserved'],
                'unreserved': self.inventory.get_unreserved_stock(bay)
            }
            for bay, d in self.inventory.bays.items()
        }
        inv_msg.data = json.dumps(inv_data)
        self.inventory_pub.publish(inv_msg)

        # Publish RViz cargo markers
        markers = create_cargo_marker_array(self.robot_cargos, self.get_clock().now().to_msg())
        self.marker_pub.publish(markers)

def main(args=None):
    rclpy.init(args=args)
    node = MesSimNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
