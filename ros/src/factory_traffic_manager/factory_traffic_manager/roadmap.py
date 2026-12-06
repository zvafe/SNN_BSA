import json
import math
import heapq

class Roadmap:
    def __init__(self, json_path=None):
        self.nodes = {}
        self.adj = {}
        self.spur_nodes = set()
        self.active_locks = {}  # node_name -> robot_name

        if json_path:
            self.load(json_path)

    def load(self, json_path):
        with open(json_path, 'r') as f:
            data = json.load(f)

        self.nodes = data.get("nodes", {})
        self.adj = {k: [] for k in self.nodes}
        self.spur_nodes = set()

        for k, v in self.nodes.items():
            if v.get("spur", False):
                self.spur_nodes.add(k)

        for u, v in data.get("edges", []):
            if u in self.adj and v in self.adj:
                dist = self.euclidean_distance(self.nodes[u]["pos"], self.nodes[v]["pos"])
                self.adj[u].append((v, dist))

    @staticmethod
    def euclidean_distance(p1, p2):
        return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

    def get_node_pos(self, node_name):
        return self.nodes[node_name]["pos"]

    def find_nearest_node(self, pos, filter_type=None):
        best_node = None
        best_dist = float('inf')
        for k, v in self.nodes.items():
            if filter_type and v.get("type") != filter_type:
                continue
            d = self.euclidean_distance(pos, v["pos"])
            if d < best_dist:
                best_dist = d
                best_node = k
        return best_node, best_dist

    def shortest_path(self, start_node, goal_node, reserved_by=None):
        """
        Dijkstra shortest path with spur reservation awareness:
        Cannot traverse a locked spur unless locked by `reserved_by`.
        """
        if start_node == goal_node:
            return [start_node], 0.0

        pq = [(0.0, start_node, [start_node])]
        visited = set()

        while pq:
            cost, curr, path = heapq.heappop(pq)
            if curr in visited:
                continue
            visited.add(curr)

            if curr == goal_node:
                return path, cost

            for nxt, edge_cost in self.adj.get(curr, []):
                # Check exclusive spur lock
                if nxt in self.spur_nodes and nxt in self.active_locks:
                    if self.active_locks[nxt] != reserved_by:
                        continue  # Locked by another robot

                if nxt not in visited:
                    heapq.heappush(pq, (cost + edge_cost, nxt, path + [nxt]))

        return None, float('inf')

    def acquire_lock(self, node_name, robot_name):
        if node_name not in self.spur_nodes:
            return True
        if node_name in self.active_locks and self.active_locks[node_name] != robot_name:
            return False
        self.active_locks[node_name] = robot_name
        return True

    def release_lock(self, node_name, robot_name):
        if self.active_locks.get(node_name) == robot_name:
            del self.active_locks[node_name]
            return True
        return False

    def release_all_for_robot(self, robot_name):
        to_del = [k for k, v in self.active_locks.items() if v == robot_name]
        for k in to_del:
            del self.active_locks[k]
