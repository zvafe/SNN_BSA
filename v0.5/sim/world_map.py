"""2D Python map extracted from the Gazebo Harmonic SDF world and roadmap."""

from __future__ import annotations

import heapq
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


_V05_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SDF_PATH = os.path.join(_V05_DIR, "maps", "factory_layout_jti.sdf")
DEFAULT_ROADMAP_PATH = os.path.join(_V05_DIR, "maps", "layout_jti_roadmap.json")


@dataclass(frozen=True)
class AABB:
    """Axis-aligned bounding box in 2D world coordinates (meters)."""

    name: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def center(self) -> Tuple[float, float]:
        return (0.5 * (self.min_x + self.max_x), 0.5 * (self.min_y + self.max_y))

    @property
    def size(self) -> Tuple[float, float]:
        return (self.max_x - self.min_x, self.max_y - self.min_y)

    def distance_to_point(self, x: float, y: float) -> float:
        """Euclidean distance from point (x, y) to the closest point on this AABB."""
        cx = max(self.min_x, min(x, self.max_x))
        cy = max(self.min_y, min(y, self.max_y))
        return math.hypot(x - cx, y - cy)

    def intersects_circle(self, x: float, y: float, radius: float) -> bool:
        return self.distance_to_point(x, y) < radius

    def ray_intersect(
        self, ox: float, oy: float, dx: float, dy: float, max_range: float
    ) -> Optional[float]:
        """Slab method ray-AABB intersection. Returns distance t in [0, max_range] or None."""
        t_min = 0.0
        t_max = max_range

        for o, d, b_min, b_max in (
            (ox, dx, self.min_x, self.max_x),
            (oy, dy, self.min_y, self.max_y),
        ):
            if abs(d) < 1e-12:
                if o < b_min or o > b_max:
                    return None
            else:
                inv_d = 1.0 / d
                t1 = (b_min - o) * inv_d
                t2 = (b_max - o) * inv_d
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return None

        if 0.0 <= t_min <= max_range:
            return t_min
        return None


def _parse_pose(pose_text: Optional[str]) -> Tuple[float, float, float, float, float, float]:
    if not pose_text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(v) for v in pose_text.strip().split()]
    while len(vals) < 6:
        vals.append(0.0)
    return tuple(vals[:6])  # type: ignore[return-value]


class WorldMap:
    """2D simulation map built from Gazebo SDF geometry and topological roadmap."""

    def __init__(
        self,
        sdf_path: str = DEFAULT_SDF_PATH,
        roadmap_path: str = DEFAULT_ROADMAP_PATH,
        resolution: float = 0.02,
    ):
        self.sdf_path = sdf_path
        self.roadmap_path = roadmap_path
        self.resolution = resolution

        self.width_m: float = 8.0
        self.height_m: float = 6.0
        self.obstacles: List[AABB] = []
        self._parse_sdf(sdf_path)

        self.nodes: Dict[str, dict] = {}
        self.edges: List[Tuple[str, str]] = []
        self.adj: Dict[str, List[Tuple[str, float]]] = {}
        self._load_roadmap(roadmap_path)

        self._dist_cache: Dict[Tuple[str, str], float] = {}
        self._path_cache: Dict[Tuple[str, str], List[str]] = {}
        self._precompute_all_pairs()

        # Build 2D occupancy grid (0 = occupied, 254 = free)
        self.nx = int(round(self.width_m / self.resolution))
        self.ny = int(round(self.height_m / self.resolution))
        self.occupancy_grid = self._rasterize_grid()

    def _parse_sdf(self, sdf_path: str) -> None:
        if not os.path.exists(sdf_path):
            raise FileNotFoundError(f"Gazebo SDF world not found: {sdf_path}")

        tree = ET.parse(sdf_path)
        root = tree.getroot()
        world = root.find("world")
        if world is None:
            raise ValueError(f"No <world> element found in {sdf_path}")

        for model in world.findall("model"):
            model_name = model.get("name", "unnamed")
            m_pose = _parse_pose(model.findtext("pose"))

            # Extract floor size if present
            if model_name == "factory_floor":
                for link in model.findall("link"):
                    col = link.find("collision")
                    if col is not None:
                        size_text = col.findtext("geometry/box/size")
                        if size_text:
                            sx, sy, _ = [float(v) for v in size_text.strip().split()]
                            self.width_m = sx
                            self.height_m = sy
                continue

            # Parse all links with <collision><geometry><box><size>
            for link in model.findall("link"):
                link_name = link.get("name", "link")
                l_pose = _parse_pose(link.findtext("pose"))
                for col in link.findall("collision"):
                    c_pose = _parse_pose(col.findtext("pose"))
                    size_text = col.findtext("geometry/box/size")
                    if not size_text:
                        continue
                    sx, sy, sz = [float(v) for v in size_text.strip().split()]
                    # Ignore flat floor-level markers
                    if sz < 0.05:
                        continue

                    cx = m_pose[0] + l_pose[0] + c_pose[0]
                    cy = m_pose[1] + l_pose[1] + c_pose[1]
                    self.obstacles.append(
                        AABB(
                            name=f"{model_name}/{link_name}",
                            min_x=cx - sx * 0.5,
                            min_y=cy - sy * 0.5,
                            max_x=cx + sx * 0.5,
                            max_y=cy + sy * 0.5,
                        )
                    )

    def _load_roadmap(self, roadmap_path: str) -> None:
        if not os.path.exists(roadmap_path):
            raise FileNotFoundError(f"Roadmap JSON not found: {roadmap_path}")

        with open(roadmap_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.nodes = data.get("nodes", {})
        self.edges = [tuple(e) for e in data.get("edges", [])]
        self.adj = {nid: [] for nid in self.nodes}
        for u, v in self.edges:
            if u in self.nodes and v in self.nodes:
                pu = self.nodes[u]["pos"]
                pv = self.nodes[v]["pos"]
                w = math.hypot(pv[0] - pu[0], pv[1] - pu[1])
                self.adj[u].append((v, w))

    def _rasterize_grid(self) -> np.ndarray:
        grid = np.full((self.ny, self.nx), 254, dtype=np.uint8)
        for obs in self.obstacles:
            min_ix = max(0, int(math.floor(obs.min_x / self.resolution)))
            max_ix = min(self.nx, int(math.ceil(obs.max_x / self.resolution)))
            min_iy = max(0, int(math.floor(obs.min_y / self.resolution)))
            max_iy = min(self.ny, int(math.ceil(obs.max_y / self.resolution)))
            grid[min_iy:max_iy, min_ix:max_ix] = 0
        return grid

    # ------------------------------------------------------------------
    # Semantic location helpers
    # ------------------------------------------------------------------
    def get_bays(self) -> Dict[str, dict]:
        return {k: v for k, v in self.nodes.items() if v.get("type") == "bay"}

    def get_delivery_stations(self) -> Dict[str, dict]:
        return {k: v for k, v in self.nodes.items() if v.get("type") == "intake"}

    def get_charging_docks(self) -> Dict[str, dict]:
        return {k: v for k, v in self.nodes.items() if v.get("type") == "dock"}

    def get_node_pos(self, node_id: str) -> Tuple[float, float]:
        pos = self.nodes[node_id]["pos"]
        return (float(pos[0]), float(pos[1]))

    # ------------------------------------------------------------------
    # Geometry & Collision queries
    # ------------------------------------------------------------------
    def is_point_free(self, x: float, y: float, margin: float = 0.07) -> bool:
        if x < margin or x > self.width_m - margin or y < margin or y > self.height_m - margin:
            return False
        for obs in self.obstacles:
            if obs.intersects_circle(x, y, margin):
                return False
        return True

    def is_segment_free(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        margin: float = 0.08,
        step: float = 0.03,
    ) -> bool:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if dist < 1e-6:
            return self.is_point_free(p1[0], p1[1], margin)
        n_steps = max(2, int(math.ceil(dist / step)))
        for i in range(n_steps + 1):
            t = i / n_steps
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            if not self.is_point_free(x, y, margin):
                return False
        return True

    def sample_free_position(
        self,
        rng: np.random.Generator,
        margin: float = 0.20,
        avoid_positions: Optional[List[Tuple[float, float]]] = None,
        min_other_dist: float = 0.35,
    ) -> Tuple[float, float]:
        avoid = avoid_positions or []
        for _ in range(2000):
            x = float(rng.uniform(margin + 0.1, self.width_m - margin - 0.1))
            y = float(rng.uniform(margin + 0.1, self.height_m - margin - 0.1))
            if not self.is_point_free(x, y, margin=margin):
                continue
            if any(math.hypot(x - ax, y - ay) < min_other_dist for ax, ay in avoid):
                continue
            return (x, y)
        raise RuntimeError("Failed to sample a free position on the map.")

    def raycast(
        self, ox: float, oy: float, angle: float, max_range: float = 2.0
    ) -> float:
        """Cast a ray against map obstacles and return hit distance in [0, max_range]."""
        dx = math.cos(angle)
        dy = math.sin(angle)
        best = max_range
        for obs in self.obstacles:
            t = obs.ray_intersect(ox, oy, dx, dy, best)
            if t is not None and t < best:
                best = t
        return best

    # ------------------------------------------------------------------
    # Path Planning (Roadmap Dijkstra + Line-of-Sight + Grid A* fallback)
    # ------------------------------------------------------------------
    def _nearest_node(
        self,
        pos: Tuple[float, float],
        require_los: bool = True,
        margin: float = 0.08,
        prefer_waypoint: bool = True,
    ) -> Optional[str]:
        # If pos is right on a known roadmap node (including bays, intakes, docks),
        # snap directly to that node so Dijkstra follows its true spur junction edge.
        best_exact: Optional[Tuple[float, str]] = None
        for nid, data in self.nodes.items():
            npos = (float(data["pos"][0]), float(data["pos"][1]))
            d = math.hypot(npos[0] - pos[0], npos[1] - pos[1])
            if d <= 0.15 and (best_exact is None or d < best_exact[0]):
                best_exact = (d, nid)
        if best_exact is not None:
            return best_exact[1]

        candidates: List[Tuple[float, str]] = []
        for nid, data in self.nodes.items():
            if prefer_waypoint and data.get("spur", False):
                continue
            npos = (float(data["pos"][0]), float(data["pos"][1]))
            d = math.hypot(npos[0] - pos[0], npos[1] - pos[1])
            candidates.append((d, nid))
        if not candidates and prefer_waypoint:
            return self._nearest_node(pos, require_los=require_los, margin=margin, prefer_waypoint=False)
        candidates.sort(key=lambda item: item[0])

        if not require_los:
            return candidates[0][1] if candidates else None

        for _, nid in candidates:
            npos = self.get_node_pos(nid)
            if self.is_segment_free(pos, npos, margin=margin):
                return nid
        return candidates[0][1] if candidates else None

    def _precompute_all_pairs(self) -> None:
        """Precompute all-pairs shortest paths and distances on the roadmap."""
        for start_id in self.nodes:
            dist: Dict[str, float] = {start_id: 0.0}
            prev: Dict[str, str] = {}
            pq: List[Tuple[float, str]] = [(0.0, start_id)]
            while pq:
                d, u = heapq.heappop(pq)
                if d > dist.get(u, float("inf")):
                    continue
                for v, w in self.adj.get(u, []):
                    nd = d + w
                    if nd < dist.get(v, float("inf")):
                        dist[v] = nd
                        prev[v] = u
                        heapq.heappush(pq, (nd, v))
            for goal_id, d in dist.items():
                self._dist_cache[(start_id, goal_id)] = d
                if start_id == goal_id:
                    self._path_cache[(start_id, goal_id)] = [start_id]
                else:
                    path = [goal_id]
                    while path[-1] != start_id:
                        path.append(prev[path[-1]])
                    path.reverse()
                    self._path_cache[(start_id, goal_id)] = path

    def _dijkstra_nodes(self, start_id: str, goal_id: str) -> Optional[List[str]]:
        if (start_id, goal_id) in self._path_cache:
            return list(self._path_cache[(start_id, goal_id)])
        if start_id == goal_id:
            return [start_id]
        dist: Dict[str, float] = {start_id: 0.0}
        prev: Dict[str, str] = {}
        pq: List[Tuple[float, str]] = [(0.0, start_id)]

        while pq:
            d, u = heapq.heappop(pq)
            if u == goal_id:
                path = [goal_id]
                while path[-1] != start_id:
                    path.append(prev[path[-1]])
                path.reverse()
                return path
            if d > dist.get(u, float("inf")):
                continue
            for v, w in self.adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        return None

    def plan_path(
        self,
        start_pos: Tuple[float, float],
        goal_pos: Tuple[float, float],
        margin: float = 0.08,
    ) -> List[Tuple[float, float]]:
        """Plan a collision-free waypoint path from start_pos to goal_pos."""
        start_node = self._nearest_node(start_pos, require_los=True, margin=margin)
        goal_node = self._nearest_node(goal_pos, require_los=True, margin=margin)

        direct_dist = math.hypot(goal_pos[0] - start_pos[0], goal_pos[1] - start_pos[1])
        direct_allowed = (
            start_node == goal_node
            or (
                start_node is not None
                and goal_node is not None
                and any(v == goal_node for v, _ in self.adj.get(start_node, []))
            )
        )
        if direct_allowed and direct_dist <= 1.2 and self.is_segment_free(start_pos, goal_pos, margin=margin):
            return [goal_pos]

        if start_node and goal_node:
            node_path = self._dijkstra_nodes(start_node, goal_node)
            if node_path:
                pts = [self.get_node_pos(nid) for nid in node_path]
                if math.hypot(pts[-1][0] - goal_pos[0], pts[-1][1] - goal_pos[1]) > 0.03:
                    pts.append(goal_pos)
                # Drop redundant first node if already very close
                if len(pts) > 1 and math.hypot(pts[0][0] - start_pos[0], pts[0][1] - start_pos[1]) < 0.05:
                    pts.pop(0)
                return pts

        # Fallback: coarse 2D grid A* (0.10m cell)
        return self._grid_astar(start_pos, goal_pos, cell_size=0.10, margin=margin)

    def path_length(self, start_pos: Tuple[float, float], goal_pos: Tuple[float, float]) -> float:
        pts = self.plan_path(start_pos, goal_pos)
        total = 0.0
        cur = start_pos
        for p in pts:
            total += math.hypot(p[0] - cur[0], p[1] - cur[1])
            cur = p
        return total

    def _grid_astar(
        self,
        start_pos: Tuple[float, float],
        goal_pos: Tuple[float, float],
        cell_size: float = 0.10,
        margin: float = 0.08,
    ) -> List[Tuple[float, float]]:
        gw = int(round(self.width_m / cell_size))
        gh = int(round(self.height_m / cell_size))

        def to_cell(p: Tuple[float, float]) -> Tuple[int, int]:
            ix = max(0, min(gw - 1, int(p[0] / cell_size)))
            iy = max(0, min(gh - 1, int(p[1] / cell_size)))
            return (ix, iy)

        def to_world(c: Tuple[int, int]) -> Tuple[float, float]:
            return ((c[0] + 0.5) * cell_size, (c[1] + 0.5) * cell_size)

        sc = to_cell(start_pos)
        gc = to_cell(goal_pos)

        open_heap: List[Tuple[float, Tuple[int, int]]] = [(0.0, sc)]
        g_score: Dict[Tuple[int, int], float] = {sc: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        ]

        while open_heap:
            _, cur = heapq.heappop(open_heap)
            if cur == gc:
                raw = [goal_pos]
                node = cur
                while node in came_from:
                    node = came_from[node]
                    if node != sc:
                        raw.append(to_world(node))
                raw.reverse()
                return raw

            for dx, dy, cost in neighbors:
                nb = (cur[0] + dx, cur[1] + dy)
                if not (0 <= nb[0] < gw and 0 <= nb[1] < gh):
                    continue
                wx, wy = to_world(nb)
                if nb != gc and not self.is_point_free(wx, wy, margin=margin):
                    continue
                ng = g_score[cur] + cost
                if ng < g_score.get(nb, float("inf")):
                    g_score[nb] = ng
                    h = math.hypot(gc[0] - nb[0], gc[1] - nb[1])
                    came_from[nb] = cur
                    heapq.heappush(open_heap, (ng + h, nb))

        return [goal_pos]
