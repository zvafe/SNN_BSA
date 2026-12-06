import math
import time

class PurePursuitTracker:
    def __init__(self, lookahead_dist=0.20, max_v=0.25, max_w=1.4, goal_tolerance=0.10):
        self.lookahead_dist = lookahead_dist
        self.max_v = max_v
        self.max_w = max_w
        self.goal_tolerance = goal_tolerance
        self.near_goal_since = {}  # robot identifier / goal timestamp

    @staticmethod
    def normalize_angle(angle):
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def step(self, current_pos, current_yaw, path_points, robot_name="default"):
        """
        current_pos: (x, y)
        current_yaw: float (radians)
        path_points: list of [x, y] coordinates
        Returns: (linear_v, angular_w, is_goal_reached)
        """
        if not path_points:
            return 0.0, 0.0, True

        target_point = path_points[-1]
        dist_to_goal = math.hypot(target_point[0] - current_pos[0], target_point[1] - current_pos[1])

        # 1. Immediate Goal Arrival check
        if dist_to_goal <= self.goal_tolerance:
            if robot_name in self.near_goal_since:
                del self.near_goal_since[robot_name]
            return 0.0, 0.0, True

        # 2. Advance intermediate waypoints along roadmap
        # Do NOT cut corners across spur divider walls: advance sequentially
        while len(path_points) > 1:
            dist_to_first = math.hypot(path_points[0][0] - current_pos[0], path_points[0][1] - current_pos[1])
            if dist_to_first < 0.18:
                path_points.pop(0)
            else:
                break

        # Select the active waypoint: path_points[0] ensures strict corridor compliance
        selected_pt = path_points[0]
        if len(path_points) > 1 and math.hypot(selected_pt[0] - current_pos[0], selected_pt[1] - current_pos[1]) < 0.10:
            selected_pt = path_points[1]

        dx = selected_pt[0] - current_pos[0]
        dy = selected_pt[1] - current_pos[1]
        target_angle = math.atan2(dy, dx)
        alpha = self.normalize_angle(target_angle - current_yaw)

        # 3. Anti-Spin & Arrival Latch:
        # If robot is within 0.16m of final goal and heading error is large, it has arrived on pad!
        # Continuing to spin in place would trigger infinite oscillation.
        if len(path_points) == 1 and dist_to_goal <= 0.16:
            if abs(alpha) > 0.8:
                if robot_name in self.near_goal_since:
                    del self.near_goal_since[robot_name]
                return 0.0, 0.0, True

        # Stall Watchdog: if near goal for > 1.2s, declare arrived
        now = time.time()
        if dist_to_goal < 0.20:
            if robot_name not in self.near_goal_since:
                self.near_goal_since[robot_name] = now
            elif now - self.near_goal_since[robot_name] > 1.2:
                del self.near_goal_since[robot_name]
                return 0.0, 0.0, True
        else:
            if robot_name in self.near_goal_since:
                del self.near_goal_since[robot_name]

        # 4. Proportional Deceleration near destination
        if dist_to_goal < 0.40:
            speed_cap = max(0.06, min(self.max_v, dist_to_goal * 0.75))
        else:
            speed_cap = self.max_v

        # 5. Regulated velocity & curvature
        if abs(alpha) > 1.1:
            # In-place pivot for sharp turns, with controlled angular rate
            v = 0.0
            w = math.copysign(min(self.max_w, 0.8), alpha)
        else:
            v = speed_cap * max(0.25, math.cos(alpha))
            w = (2.0 * math.sin(alpha) / max(0.15, self.lookahead_dist)) * v
            w = max(-self.max_w, min(self.max_w, w))

        return v, w, False
