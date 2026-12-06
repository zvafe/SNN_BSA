"""
Urgency-Weighted EDF-Hungarian Baseline Dispatcher.
Solves global bipartite matching using linear_sum_assignment with cost matrix:
C_ij = alpha * t_hat_ij - beta * urgency_j
"""

import math
import numpy as np
from typing import List, Tuple
from scipy.optimize import linear_sum_assignment

import rclpy
from factory_orchestrator.base_dispatcher import BaseDispatcher

class EdfHungarianDispatcher(BaseDispatcher):
    def __init__(self):
        super().__init__('edf_hungarian_dispatcher')
        self.alpha = 1.0  # Weight on travel time
        self.beta = 2.5   # Weight on urgency

    def solve_dispatch(self, idle_robots: List[str], pending_orders: List[dict]) -> List[Tuple[str, dict]]:
        if not idle_robots or not pending_orders:
            return []

        # Candidate pool: up to number of available robots
        n_candidates = min(len(pending_orders), len(idle_robots) * 2)
        candidate_orders = pending_orders[:n_candidates]

        n_r = len(idle_robots)
        n_o = len(candidate_orders)
        cost_matrix = np.zeros((n_r, n_o), dtype=float)

        for i, r_name in enumerate(idle_robots):
            r_pos = self.robots[r_name]['pos']
            for j, order in enumerate(candidate_orders):
                bay_pos = self.roadmap.nodes.get(order['source_bay'], {}).get("pos", [0.0, 0.0])
                # Distance to source bay
                dist = math.hypot(bay_pos[0] - r_pos[0], bay_pos[1] - r_pos[1])
                t_travel = dist / 0.30  # Nomimal speed 0.3 m/s

                # Urgency: Earlier orders or orders for starving lines receive higher urgency
                # In standard sequence, index gives EDF priority
                order_priority = 1.0 / (j + 1.0)
                urgency = order_priority * 5.0

                cost = self.alpha * t_travel - self.beta * urgency
                cost_matrix[i, j] = cost

        # Solve optimal bipartite matching
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        assignments = []
        for r_idx, o_idx in zip(row_ind, col_ind):
            assignments.append((idle_robots[r_idx], candidate_orders[o_idx]))

        return assignments

def main(args=None):
    rclpy.init(args=args)
    node = EdfHungarianDispatcher()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
