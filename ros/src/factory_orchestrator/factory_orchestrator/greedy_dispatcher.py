"""
Greedy Nearest-Robot Baseline Dispatcher.
Assigns the nearest available idle robot to the next pending order.
"""

import math
from typing import List, Tuple
import rclpy
from factory_orchestrator.base_dispatcher import BaseDispatcher

class GreedyDispatcher(BaseDispatcher):
    def __init__(self):
        super().__init__('greedy_dispatcher')

    def solve_dispatch(self, idle_robots: List[str], pending_orders: List[dict]) -> List[Tuple[str, dict]]:
        if not idle_robots or not pending_orders:
            return []

        assignments = []
        available_robots = list(idle_robots)
        available_orders = list(pending_orders)
        assigned_bays = set()

        # Find bays currently occupied or targeted by in-flight robots
        occupied_bays = set()
        for r in self.robots.values():
            if r['state'] in ('MOVING_TO_BAY', 'LOADING') and r['active_order']:
                occupied_bays.add(r['active_order'].get('source_bay'))

        while available_robots and available_orders:
            best_pair = None
            best_dist = float('inf')

            # 1. Prefer orders targeting bays that are completely free
            for order in available_orders:
                bay = order['source_bay']
                if bay in occupied_bays or bay in assigned_bays:
                    continue
                bay_pos = self.roadmap.nodes.get(bay, {}).get("pos", [0.0, 0.0])
                for r_name in available_robots:
                    r_pos = self.robots[r_name]['pos']
                    dist = math.hypot(bay_pos[0] - r_pos[0], bay_pos[1] - r_pos[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (r_name, order)

            # 2. Fallback to nearest robot for first available order if all target occupied bays
            if not best_pair and available_orders:
                order = available_orders[0]
                bay_pos = self.roadmap.nodes.get(order['source_bay'], {}).get("pos", [0.0, 0.0])
                for r_name in available_robots:
                    r_pos = self.robots[r_name]['pos']
                    dist = math.hypot(bay_pos[0] - r_pos[0], bay_pos[1] - r_pos[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_pair = (r_name, order)

            if best_pair:
                best_robot, chosen_order = best_pair
                assignments.append((best_robot, chosen_order))
                assigned_bays.add(chosen_order['source_bay'])
                available_robots.remove(best_robot)
                available_orders.remove(chosen_order)
            else:
                break

        return assignments

def main(args=None):
    rclpy.init(args=args)
    node = GreedyDispatcher()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
