"""Khepera 4 differential-drive robot model with front-facing ultrasonic sensor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .world_map import WorldMap


def normalize_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def ray_circle_intersect(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    cx: float,
    cy: float,
    radius: float,
    max_range: float,
) -> Optional[float]:
    """Ray-circle intersection returning nearest hit distance t in [0, max_range]."""
    fx = ox - cx
    fy = oy - cy
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - radius * radius
    disc = b * b - 4.0 * c  # a = 1 since (dx, dy) is unit vector
    if disc < 0.0:
        return None
    sqrt_disc = math.sqrt(disc)
    t1 = (-b - sqrt_disc) * 0.5
    if 0.0 <= t1 <= max_range:
        return t1
    t2 = (-b + sqrt_disc) * 0.5
    if 0.0 <= t2 <= max_range:
        return t2
    return None


@dataclass
class UltrasonicReading:
    """Front-facing ultrasonic sensor reading (Khepera 4 us_2)."""

    rays: List[float]
    min_distance: float
    angles_rel: List[float]


@dataclass
class Khepera4Robot:
    """2D simulation model of the Khepera 4 differential-drive robot."""

    robot_id: str
    x: float
    y: float
    theta: float = 0.0

    # Physical constants from khepera4.urdf.xacro
    radius: float = 0.070
    wheel_separation: float = 0.1054
    wheel_radius: float = 0.021
    us_offset_x: float = 0.0636
    us_min_range: float = 0.02
    us_max_range: float = 2.00
    us_half_fov: float = 0.2618  # +/- 15 deg
    us_samples: int = 5

    # Motion limits
    max_linear_vel: float = 0.55
    max_angular_vel: float = 2.80
    max_linear_accel: float = 2.00
    max_angular_accel: float = 4.00

    # Dynamic state
    v: float = 0.0
    w: float = 0.0
    total_distance: float = 0.0
    collision_count: int = 0
    in_collision: bool = False
    last_ultrasonic: Optional[UltrasonicReading] = field(default=None, repr=False)

    @property
    def pos(self) -> Tuple[float, float]:
        return (self.x, self.y)

    @property
    def wheel_velocities(self) -> Tuple[float, float]:
        """Return (left_wheel_rad_s, right_wheel_rad_s)."""
        v_l = self.v - 0.5 * self.w * self.wheel_separation
        v_r = self.v + 0.5 * self.w * self.wheel_separation
        return (v_l / self.wheel_radius, v_r / self.wheel_radius)

    def sense_front_ultrasonic(
        self, world_map: WorldMap, other_robots: List[Khepera4Robot]
    ) -> UltrasonicReading:
        """Simulate the front-facing ultrasonic sensor (us_2) against map & robots."""
        sx = self.x + self.us_offset_x * math.cos(self.theta)
        sy = self.y + self.us_offset_x * math.sin(self.theta)

        angles_rel = np.linspace(-self.us_half_fov, self.us_half_fov, self.us_samples).tolist()
        rays: List[float] = []

        for rel in angles_rel:
            ang = self.theta + rel
            dx = math.cos(ang)
            dy = math.sin(ang)

            best = world_map.raycast(sx, sy, ang, self.us_max_range)

            for other in other_robots:
                if other.robot_id == self.robot_id:
                    continue
                t = ray_circle_intersect(
                    sx, sy, dx, dy, other.x, other.y, other.radius, best
                )
                if t is not None and t < best:
                    best = t

            rays.append(max(self.us_min_range, best))

        reading = UltrasonicReading(
            rays=rays,
            min_distance=min(rays) if rays else self.us_max_range,
            angles_rel=angles_rel,
        )
        self.last_ultrasonic = reading
        return reading

    def compute_velocity_command(
        self,
        target: Tuple[float, float],
        other_robots: List[Khepera4Robot],
        ultrasonic: UltrasonicReading,
        min_robot_clearance: float = 0.20,
    ) -> Tuple[float, float]:
        """Differential-drive waypoint tracker with front ultrasonic & neighbor safety."""
        dx = target[0] - self.x
        dy = target[1] - self.y
        dist_to_target = math.hypot(dx, dy)

        if dist_to_target < 0.02:
            return (0.0, 0.0)

        desired_heading = math.atan2(dy, dx)
        heading_err = normalize_angle(desired_heading - self.theta)

        # Turn in place if heading error is large
        if abs(heading_err) > 0.65:
            v_cmd = 0.05 * self.max_linear_vel
            w_cmd = max(-self.max_angular_vel, min(self.max_angular_vel, 2.5 * heading_err))
        else:
            v_cmd = min(self.max_linear_vel, 1.4 * dist_to_target)
            v_cmd *= max(0.15, math.cos(heading_err))
            w_cmd = max(-self.max_angular_vel, min(self.max_angular_vel, 2.8 * heading_err))

        # Front ultrasonic obstacle slowdown / gentle steering
        us_min = ultrasonic.min_distance
        if us_min < 0.22:
            # Check if a neighbor robot is directly ahead in the cone
            v_cmd *= max(0.0, (us_min - 0.08) / 0.14)
            # Bias turn toward the side with more clearance
            left_clear = sum(ultrasonic.rays[self.us_samples // 2 + 1 :])
            right_clear = sum(ultrasonic.rays[: self.us_samples // 2])
            if abs(left_clear - right_clear) > 0.05 and abs(heading_err) < 0.6:
                w_cmd += 0.9 if left_clear > right_clear else -0.9

        # Neighbor proximity yield (prevents bumping in all directions)
        for other in other_robots:
            if other.robot_id == self.robot_id:
                continue
            ox = other.x - self.x
            oy = other.y - self.y
            d = math.hypot(ox, oy)
            if d < min_robot_clearance:
                angle_to_other = math.atan2(oy, ox)
                rel_angle = abs(normalize_angle(angle_to_other - self.theta))
                # If the other robot is in front of us, slow down or stop and bias right
                if rel_angle < 0.95:
                    scale = max(0.0, (d - (2 * self.radius + 0.025)) / max(0.01, min_robot_clearance - 2 * self.radius))
                    v_cmd = min(v_cmd, self.max_linear_vel * scale)
                    if rel_angle < 0.45 and dist_to_target > 0.35:
                        w_cmd -= 0.75
                    if d < 2 * self.radius + 0.035:
                        v_cmd = 0.0

        w_cmd = max(-self.max_angular_vel, min(self.max_angular_vel, w_cmd))
        return (v_cmd, w_cmd)

    def step(
        self,
        cmd_v: float,
        cmd_w: float,
        dt: float,
        world_map: WorldMap,
        other_robots: List[Khepera4Robot],
    ) -> None:
        """Advance differential-drive kinematics by dt with acceleration limits."""
        cmd_v = max(-self.max_linear_vel, min(self.max_linear_vel, cmd_v))
        cmd_w = max(-self.max_angular_vel, min(self.max_angular_vel, cmd_w))

        dv = max(-self.max_linear_accel * dt, min(self.max_linear_accel * dt, cmd_v - self.v))
        dw = max(-self.max_angular_accel * dt, min(self.max_angular_accel * dt, cmd_w - self.w))
        self.v += dv
        self.w += dw

        # Midpoint integration
        mid_theta = self.theta + 0.5 * self.w * dt
        new_x = self.x + self.v * math.cos(mid_theta) * dt
        new_y = self.y + self.v * math.sin(mid_theta) * dt
        new_theta = normalize_angle(self.theta + self.w * dt)

        # Check wall/obstacle collision
        hit_wall = not world_map.is_point_free(new_x, new_y, margin=self.radius)
        hit_robot = False
        for other in other_robots:
            if other.robot_id == self.robot_id:
                continue
            if math.hypot(new_x - other.x, new_y - other.y) < (self.radius + other.radius):
                hit_robot = True
                break

        if hit_wall or hit_robot:
            if not self.in_collision:
                self.collision_count += 1
                self.in_collision = True
            # Stop linear motion on collision, allow rotation
            self.v = 0.0
            self.theta = new_theta
        else:
            self.in_collision = False
            self.total_distance += math.hypot(new_x - self.x, new_y - self.y)
            self.x = new_x
            self.y = new_y
            self.theta = new_theta
