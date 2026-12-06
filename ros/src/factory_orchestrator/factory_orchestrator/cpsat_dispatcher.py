"""
Google OR-Tools CP-SAT Baseline Dispatcher.
Solves rolling-horizon task assignment with an exact constraint programming formulation
under a strict 50 ms wall-clock time limit.
"""

import math
from typing import List, Tuple
from ortools.sat.python import cp_model

import rclpy
from factory_orchestrator.base_dispatcher import BaseDispatcher

class CpSatDispatcher(BaseDispatcher):
    def __init__(self):
        super().__init__('cpsat_dispatcher')
        self.time_limit_sec = 0.050  # Strict 50 ms cap per Blueprint Invariant

    def solve_dispatch(self, idle_robots: List[str], pending_orders: List[dict]) -> List[Tuple[str, dict]]:
        if not idle_robots or not pending_orders:
            return []

        # Candidate pool: up to number of available robots * 2
        candidate_orders = pending_orders[:len(idle_robots) * 2]
        model = cp_model.CpModel()

        # Decision variables: x[i, j] == 1 if robot i assigned to order j
        x = {}
        for i, r_name in enumerate(idle_robots):
            for j, order in enumerate(candidate_orders):
                x[i, j] = model.NewBoolVar(f"x_{i}_{j}")

        # Constraint 1: Each idle robot is assigned at most 1 task
        for i in range(len(idle_robots)):
            model.Add(sum(x[i, j] for j in range(len(candidate_orders))) <= 1)

        # Constraint 2: Each task is assigned to at most 1 robot
        for j in range(len(candidate_orders)):
            model.Add(sum(x[i, j] for i in range(len(idle_robots))) <= 1)

        # Objective: Maximize assignments and priority while minimizing travel cost
        # Cost integerized for CP-SAT
        objective_terms = []
        for i, r_name in enumerate(idle_robots):
            r_pos = self.robots[r_name]['pos']
            for j, order in enumerate(candidate_orders):
                bay_pos = self.roadmap.nodes.get(order['source_bay'], {}).get("pos", [0.0, 0.0])
                dist = math.hypot(bay_pos[0] - r_pos[0], bay_pos[1] - r_pos[1])
                t_travel_scaled = int(dist * 100)  # integer travel cost

                # Priority bonus for early tasks in queue
                priority_bonus = int((len(candidate_orders) - j) * 500)
                # Assignment incentive
                reward = 1000 + priority_bonus - t_travel_scaled
                objective_terms.append(x[i, j] * reward)

        model.Maximize(sum(objective_terms))

        # Solve with strict 50ms cap
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = self.time_limit_sec
        solver.parameters.num_search_workers = 4

        status = solver.Solve(model)

        assignments = []
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for i, r_name in enumerate(idle_robots):
                for j, order in enumerate(candidate_orders):
                    if solver.Value(x[i, j]) == 1:
                        assignments.append((r_name, order))

        return assignments

def main(args=None):
    rclpy.init(args=args)
    node = CpSatDispatcher()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()
