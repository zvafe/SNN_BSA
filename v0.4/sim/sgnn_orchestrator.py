"""snnTorch + PyTorch Geometric Spiking Graph Neural Network (SGNN) Orchestrator.

Implements:
- build_hetero_graph(): converts DotWarehouseSim state into a PyG HeteroData graph
- SGNNOrchestratorNet: HeteroConv + snnTorch.Leaky stateful SNN with:
    1. Masked pointer task allocation head (robot -> task)
    2. Hybrid graph-guided continuous waypoint offset head (receding horizon H)
    3. Centralized value head for MAPPO
    4. Auxiliary firing-rate homeostasis loss (no spike penalty in RL reward)
- SGNNOrchestratorPolicy: runtime wrapper that streams WaypointCommands to DotWarehouseSim
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, SAGEConv

from .batch_queue import BatchItem
from .command_interpreter import WaypointCommand
from .dot_sim import DotWarehouseSim
from .teacher_ortools import build_task_waypoints


@dataclass
class GraphBatchMeta:
    """Metadata mapping graph node indices back to simulator entities."""

    robot_ids: List[int]
    candidate_items: List[BatchItem]
    candidate_bays: List[str]
    unloaded_mask: torch.Tensor  # [N_r] bool
    pending_mask: torch.Tensor  # [N_t] bool (tasks valid for assignment)


def build_hetero_graph(
    sim: DotWarehouseSim,
    max_tasks: int = 12,
    device: Optional[torch.device] = None,
) -> Tuple[HeteroData, GraphBatchMeta]:
    """Construct a PyG HeteroData graph from current DotWarehouseSim state."""
    dev = device or torch.device("cpu")
    wm = sim.world_map
    W, H = max(wm.width_m, 1e-3), max(wm.height_m, 1e-3)
    states = sim.interpreter.get_states()
    robot_ids = sorted(states.keys())
    n_r = len(robot_ids)

    # 1. Candidate tasks (PENDING + ASSIGNED to unloaded robots)
    candidate_items: List[BatchItem] = []
    candidate_bays: List[str] = []
    for batch_idx, batch in enumerate(sim.batch_queue.batches):
        if batch.is_completed:
            continue
        for item in batch.items:
            if item.status == "COMPLETED":
                continue
            bays = sim.inventory.find_bays_for_item(item.item)
            if not bays and item.source_bay:
                bays = [item.source_bay]
            if not bays:
                continue
            # Pick closest bay to centroid of unloaded robots for feature representation
            best_bay = item.source_bay if item.source_bay in bays else bays[0]
            candidate_items.append(item)
            candidate_bays.append(best_bay)
            if len(candidate_items) >= max_tasks:
                break
        if len(candidate_items) >= max_tasks:
            break

    n_t = len(candidate_items)
    # Ensure at least 1 dummy task node so HeteroConv always has non-empty task tensor
    has_dummy_task = n_t == 0

    # 2. Robot node features [N_r, 7]
    r_feats = []
    unloaded_list = []
    for rid in robot_ids:
        st = states[rid]
        assigned_flag = 1.0 if sim.robot_assigned_uid.get(rid) is not None else 0.0
        carrying_flag = 1.0 if st.carrying is not None else 0.0
        unloaded_list.append(st.carrying is None)
        r_feats.append([
            st.x / W,
            st.y / H,
            st.vx / max(sim.max_speed, 1e-3),
            st.vy / max(sim.max_speed, 1e-3),
            carrying_flag,
            assigned_flag,
            min(st.queue_len, 10) / 10.0,
        ])

    # 3. Task node features [max(1, N_t), 7]
    t_feats = []
    pending_list = []
    if has_dummy_task:
        t_feats.append([0.0] * 7)
        pending_list.append(False)
    else:
        for idx, (item, bay_id) in enumerate(zip(candidate_items, candidate_bays)):
            bx, by = wm.get_node_pos(bay_id)
            dx, dy = wm.get_node_pos(item.at_location)
            is_assigned = 1.0 if item.status == "ASSIGNED" else 0.0
            t_feats.append([
                bx / W,
                by / H,
                dx / W,
                dy / H,
                is_assigned,
                min(idx, 10) / 10.0,
                1.0,
            ])
            pending_list.append(True)

    # 4. Station node features [N_s, 3]
    station_ids = list(sim.DELIVERY_STATIONS)
    s_feats = []
    for sid in station_ids:
        sx, sy = wm.get_node_pos(sid)
        q_cnt = sum(1 for it in candidate_items if it.at_location == sid)
        s_feats.append([sx / W, sy / H, min(q_cnt, 10) / 10.0])

    # 5. Roadmap node features [N_m, 3]
    roadmap_ids = [nid for nid, d in wm.nodes.items() if not d.get("spur", False)]
    if not roadmap_ids:
        roadmap_ids = list(wm.nodes.keys())
    rm_idx_map = {nid: i for i, nid in enumerate(roadmap_ids)}
    m_feats = []
    for nid in roadmap_ids:
        mx, my = wm.get_node_pos(nid)
        nearby = sum(
            1 for rid in robot_ids
            if math.hypot(states[rid].x - mx, states[rid].y - my) < 1.0
        )
        m_feats.append([mx / W, my / H, nearby / max(1, n_r)])

    data = HeteroData()
    data["robot"].x = torch.tensor(r_feats, dtype=torch.float32, device=dev)
    data["task"].x = torch.tensor(t_feats, dtype=torch.float32, device=dev)
    data["station"].x = torch.tensor(s_feats, dtype=torch.float32, device=dev)
    data["roadmap"].x = torch.tensor(m_feats, dtype=torch.float32, device=dev)

    # Edges: robot <-> robot (all pairs except self)
    rr_src, rr_dst = [], []
    for i in range(n_r):
        for j in range(n_r):
            if i != j:
                rr_src.append(i)
                rr_dst.append(j)
    if not rr_src:
        rr_src, rr_dst = [0], [0]
    data["robot", "near", "robot"].edge_index = torch.tensor(
        [rr_src, rr_dst], dtype=torch.long, device=dev
    )

    # Edges: robot <-> task (dense bipartite)
    n_t_eff = len(t_feats)
    rt_src, rt_dst = [], []
    for i in range(n_r):
        for j in range(n_t_eff):
            rt_src.append(i)
            rt_dst.append(j)
    data["robot", "to_task", "task"].edge_index = torch.tensor(
        [rt_src, rt_dst], dtype=torch.long, device=dev
    )
    data["task", "to_robot", "robot"].edge_index = torch.tensor(
        [rt_dst, rt_src], dtype=torch.long, device=dev
    )

    # Edges: robot <-> nearest 2 roadmap nodes
    rm_src, rm_dst = [], []
    for i, rid in enumerate(robot_ids):
        rx, ry = states[rid].x, states[rid].y
        dists = sorted(
            (math.hypot(wm.get_node_pos(nid)[0] - rx, wm.get_node_pos(nid)[1] - ry), idx)
            for idx, nid in enumerate(roadmap_ids)
        )
        for _, m_idx in dists[:2]:
            rm_src.append(i)
            rm_dst.append(m_idx)
    data["robot", "at", "roadmap"].edge_index = torch.tensor(
        [rm_src, rm_dst], dtype=torch.long, device=dev
    )
    data["roadmap", "hosts", "robot"].edge_index = torch.tensor(
        [rm_dst, rm_src], dtype=torch.long, device=dev
    )

    # Edges: roadmap <-> roadmap
    mm_src, mm_dst = [], []
    for u, v in wm.edges:
        if u in rm_idx_map and v in rm_idx_map:
            ui, vi = rm_idx_map[u], rm_idx_map[v]
            mm_src.extend([ui, vi])
            mm_dst.extend([vi, ui])
    if not mm_src:
        mm_src, mm_dst = [0], [0]
    data["roadmap", "adj", "roadmap"].edge_index = torch.tensor(
        [mm_src, mm_dst], dtype=torch.long, device=dev
    )

    # Edges: task -> station
    st_idx_map = {sid: i for i, sid in enumerate(station_ids)}
    ts_src, ts_dst = [], []
    if has_dummy_task:
        ts_src, ts_dst = [0], [0]
    else:
        for j, item in enumerate(candidate_items):
            s_idx = st_idx_map.get(item.at_location, 0)
            ts_src.append(j)
            ts_dst.append(s_idx)
    data["task", "dest", "station"].edge_index = torch.tensor(
        [ts_src, ts_dst], dtype=torch.long, device=dev
    )
    data["station", "serves", "task"].edge_index = torch.tensor(
        [ts_dst, ts_src], dtype=torch.long, device=dev
    )

    meta = GraphBatchMeta(
        robot_ids=robot_ids,
        candidate_items=candidate_items,
        candidate_bays=candidate_bays,
        unloaded_mask=torch.tensor(unloaded_list, dtype=torch.bool, device=dev),
        pending_mask=torch.tensor(pending_list, dtype=torch.bool, device=dev),
    )
    return data, meta


class SGNNOrchestratorNet(nn.Module):
    """Stateful snnTorch Spiking Hetero-GNN for allocation & waypoint generation."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_substeps: int = 4,
        horizon_steps: int = 3,
        max_offset_m: float = 0.35,
        beta: float = 0.85,
        target_spike_rate: float = 0.20,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_substeps = num_substeps
        self.horizon_steps = horizon_steps
        self.max_offset_m = max_offset_m
        self.target_spike_rate = target_spike_rate

        # Node type input projections
        self.enc_robot = nn.Linear(7, hidden_dim)
        self.enc_task = nn.Linear(7, hidden_dim)
        self.enc_station = nn.Linear(3, hidden_dim)
        self.enc_roadmap = nn.Linear(3, hidden_dim)

        # HeteroGNN message-passing layers
        self.conv1 = HeteroConv(
            {
                ("robot", "near", "robot"): SAGEConv(hidden_dim, hidden_dim),
                ("task", "to_robot", "robot"): SAGEConv(hidden_dim, hidden_dim),
                ("roadmap", "hosts", "robot"): SAGEConv(hidden_dim, hidden_dim),
                ("robot", "to_task", "task"): SAGEConv(hidden_dim, hidden_dim),
                ("station", "serves", "task"): SAGEConv(hidden_dim, hidden_dim),
                ("robot", "at", "roadmap"): SAGEConv(hidden_dim, hidden_dim),
                ("roadmap", "adj", "roadmap"): SAGEConv(hidden_dim, hidden_dim),
                ("task", "dest", "station"): SAGEConv(hidden_dim, hidden_dim),
            },
            aggr="mean",
        )

        spike_grad = surrogate.atan(alpha=2.0)
        self.lif_robot = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)
        self.lif_task = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)
        self.lif_roadmap = snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=False)

        # Head 1: Pointer attention scorer (robot_emb x task_emb -> scalar logit)
        self.ptr_q = nn.Linear(hidden_dim, hidden_dim)
        self.ptr_k = nn.Linear(hidden_dim, hidden_dim)
        self.noop_logit = nn.Parameter(torch.zeros(1))

        # Head 2: Continuous receding-horizon waypoint lateral offsets [H * 2]
        self.waypoint_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, horizon_steps * 2),
            nn.Tanh(),
        )

        # Head 3: Centralized Critic Value Head
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Persistent membrane states (reset ONLY on env.reset())
        self.mem_robot: Optional[torch.Tensor] = None
        self.mem_task: Optional[torch.Tensor] = None
        self.mem_roadmap: Optional[torch.Tensor] = None

    def reset_membrane(self) -> None:
        """Reset all LIF membrane potentials on episode reset."""
        self.mem_robot = None
        self.mem_task = None
        self.mem_roadmap = None

    def detach_membrane(self) -> None:
        """Detach membrane tensors at truncated BPTT chunk boundaries."""
        if self.mem_robot is not None:
            self.mem_robot = self.mem_robot.detach()
        if self.mem_task is not None:
            self.mem_task = self.mem_task.detach()
        if self.mem_roadmap is not None:
            self.mem_roadmap = self.mem_roadmap.detach()

    def forward(
        self, data: HeteroData
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass over num_substeps spiking substeps.

        Returns:
            assign_logits: [N_r, N_t + 1] (last column = NO_OP)
            wp_offsets: [N_r, N_t, H, 2] continuous lateral offsets in meters
            value: scalar state value [1]
            homeostasis_loss: scalar firing-rate regularization loss
        """
        x_dict = {
            "robot": F.silu(self.enc_robot(data["robot"].x)),
            "task": F.silu(self.enc_task(data["task"].x)),
            "station": F.silu(self.enc_station(data["station"].x)),
            "roadmap": F.silu(self.enc_roadmap(data["roadmap"].x)),
        }

        n_r = x_dict["robot"].size(0)
        n_t = x_dict["task"].size(0)
        n_m = x_dict["roadmap"].size(0)
        dev = x_dict["robot"].device

        # Initialize or resize membrane states if node counts changed
        if self.mem_robot is None or self.mem_robot.size(0) != n_r:
            self.mem_robot = torch.zeros(n_r, self.hidden_dim, device=dev)
        if self.mem_task is None or self.mem_task.size(0) != n_t:
            self.mem_task = torch.zeros(n_t, self.hidden_dim, device=dev)
        if self.mem_roadmap is None or self.mem_roadmap.size(0) != n_m:
            self.mem_roadmap = torch.zeros(n_m, self.hidden_dim, device=dev)

        spk_r_acc = torch.zeros(n_r, self.hidden_dim, device=dev)
        spk_t_acc = torch.zeros(n_t, self.hidden_dim, device=dev)
        spk_m_acc = torch.zeros(n_m, self.hidden_dim, device=dev)

        for _ in range(self.num_substeps):
            conv_out = self.conv1(x_dict, data.edge_index_dict)
            spk_r, self.mem_robot = self.lif_robot(conv_out["robot"], self.mem_robot)
            spk_t, self.mem_task = self.lif_task(conv_out["task"], self.mem_task)
            spk_m, self.mem_roadmap = self.lif_roadmap(conv_out["roadmap"], self.mem_roadmap)

            spk_r_acc = spk_r_acc + spk_r
            spk_t_acc = spk_t_acc + spk_t
            spk_m_acc = spk_m_acc + spk_m

            # Feed spikes back into next substep
            x_dict = {
                "robot": spk_r,
                "task": spk_t,
                "station": x_dict["station"],
                "roadmap": spk_m,
            }

        rate_r = spk_r_acc / self.num_substeps
        rate_t = spk_t_acc / self.num_substeps
        rate_m = spk_m_acc / self.num_substeps

        # Homeostasis loss (keeps firing rate near target_spike_rate)
        mean_rate = (rate_r.mean() + rate_t.mean() + rate_m.mean()) / 3.0
        homeo_loss = (mean_rate - self.target_spike_rate) ** 2

        # Head 1: Pointer logits [N_r, N_t + 1]
        q = self.ptr_q(rate_r)  # [N_r, D]
        k = self.ptr_k(rate_t)  # [N_t, D]
        pair_logits = torch.matmul(q, k.t()) / math.sqrt(self.hidden_dim)
        noop_col = self.noop_logit.expand(n_r, 1)
        assign_logits = torch.cat([pair_logits, noop_col], dim=-1)

        # Head 2: Waypoint lateral offsets for each (robot, task) pair [N_r, N_t, H, 2]
        r_exp = rate_r.unsqueeze(1).expand(n_r, n_t, self.hidden_dim)
        t_exp = rate_t.unsqueeze(0).expand(n_r, n_t, self.hidden_dim)
        rt_cat = torch.cat([r_exp, t_exp], dim=-1)
        raw_offsets = self.waypoint_head(rt_cat)  # [N_r, N_t, H * 2]
        wp_offsets = (
            raw_offsets.view(n_r, n_t, self.horizon_steps, 2) * self.max_offset_m
        )

        # Head 3: Value
        global_feat = torch.cat([rate_r.mean(dim=0), rate_t.mean(dim=0)], dim=-1)
        value = self.value_head(global_feat)

        return assign_logits, wp_offsets, value, homeo_loss


class SGNNOrchestratorPolicy:
    """Runtime orchestrator wrapping SGNNOrchestratorNet for DotWarehouseSim."""

    def __init__(
        self,
        model: SGNNOrchestratorNet,
        device: Optional[torch.device] = None,
        deterministic: bool = True,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.deterministic = deterministic

    def reset(self) -> None:
        self.model.reset_membrane()

    @torch.no_grad()
    def step_orchestrate(self, sim: DotWarehouseSim) -> None:
        data, meta = build_hetero_graph(sim, device=self.device)
        if len(meta.candidate_items) == 0:
            return

        assign_logits, wp_offsets, _, _ = self.model(data)
        n_r = len(meta.robot_ids)
        n_t = len(meta.candidate_items)
        states = sim.interpreter.get_states()

        # Greedy conflict-free decoding over idle robots (carrying is None and queue_len == 0)
        taken_tasks = set()
        for idx, item in enumerate(meta.candidate_items):
            if item.status != "PENDING":
                taken_tasks.add(idx)

        idle_mask = torch.tensor(
            [
                (states[rid].carrying is None and states[rid].queue_len == 0)
                for rid in meta.robot_ids
            ],
            dtype=torch.bool,
            device=self.device,
        )

        probs = F.softmax(assign_logits, dim=-1)
        max_probs, _ = probs[:, :n_t].max(dim=-1)
        order = torch.argsort(max_probs, descending=True).tolist()

        chosen: Dict[int, int] = {}
        for r_idx in order:
            if not idle_mask[r_idx]:
                continue
            logits_row = assign_logits[r_idx].clone()
            has_available = False
            for t_idx in range(n_t):
                if t_idx in taken_tasks or not meta.pending_mask[t_idx]:
                    logits_row[t_idx] = -1e9
                else:
                    has_available = True
            if has_available:
                logits_row[n_t] = -1e9  # Mask NO_OP when pending tasks exist
            else:
                continue

            if self.deterministic:
                t_idx = int(torch.argmax(logits_row).item())
            else:
                dist = torch.distributions.Categorical(logits=logits_row)
                t_idx = int(dist.sample().item())
            if t_idx < n_t and t_idx not in taken_tasks and meta.pending_mask[t_idx]:
                chosen[r_idx] = t_idx
                taken_tasks.add(t_idx)

        # Release unloaded robots whose assignment changed
        for r_idx, t_idx in chosen.items():
            rid = meta.robot_ids[r_idx]
            item = meta.candidate_items[t_idx]
            if sim.robot_assigned_uid.get(rid) != item.item_uid:
                sim._release_robot_assignment(rid)

        # Build hybrid graph-guided waypoints and stream to CommandInterpreter
        for r_idx, t_idx in chosen.items():
            rid = meta.robot_ids[r_idx]
            item = meta.candidate_items[t_idx]
            bay_id = meta.candidate_bays[t_idx]
            if sim.robot_assigned_uid.get(rid) == item.item_uid and states[rid].queue_len > 0:
                continue

            st = states[rid]
            base_cmds = build_task_waypoints(
                sim, rid, (st.x, st.y), bay_id, item, carrying=None
            )
            # Apply learned continuous lateral offsets to the first H MOVE waypoints
            offsets = wp_offsets[r_idx, t_idx].cpu().tolist()
            guided_cmds: List[WaypointCommand] = []
            offset_idx = 0
            for cmd in base_cmds:
                if cmd.action == "MOVE" and offset_idx < len(offsets):
                    ox, oy = offsets[offset_idx]
                    nx, ny = cmd.x + ox, cmd.y + oy
                    if sim.world_map.is_point_free(nx, ny, margin=sim.robot_radius):
                        cmd = WaypointCommand(
                            robot_id=cmd.robot_id,
                            x=nx,
                            y=ny,
                            action=cmd.action,
                            speed_hint=cmd.speed_hint,
                            item_uid=cmd.item_uid,
                            location_id=cmd.location_id,
                        )
                    offset_idx += 1
                guided_cmds.append(cmd)

            sim.assign_task_and_waypoints(rid, item.item_uid, bay_id, guided_cmds)
