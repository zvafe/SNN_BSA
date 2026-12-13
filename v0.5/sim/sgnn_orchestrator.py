"""CT-SGNN Orchestrator (v0.5) for JTI Pipera 2-Wave Scheduling.

Implements all v0.5 research invariants:
1. 2-layer edge-conditioned HeteroGNN + snnTorch.Leaky CT-LIF backbone
   (reset_mechanism="subtract", surrogate.atan(alpha=2.0), hidden_dim=64, T_sub=4).
2. Re-injects static encoded input current enc_x at every substep (no substep starvation).
3. Persistent membranes ONLY on fixed nodes (robot N=6, station/intake K=2) with
   continuous-time decay U(t_k^-) = exp(-dt_k / tau) * U(t_{k-1}^+); ephemeral task
   and roadmap nodes always reset per forward call.
4. Explicit 5D edge features on (robot -> task) fed directly into pointer scorer MLP.
5. No wp_offsets (RobotController handles collision-free routing and DC/spur locks).
6. Unified autoregressive masked pointer decoder `decode_assignments()` shared across
   BC, PPO, and evaluation.
7. Homeostasis regularization loss (no spike penalty in RL reward).
8. Decoupled float32 NonSpikingCriticNet + matching DenseGNNOrchestratorNet ablation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import snntorch as snn
from snntorch import surrogate
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GINEConv, HeteroConv, SAGEConv

from .batch_queue import BatchItem

if TYPE_CHECKING:
    from .dot_sim import DotWarehouseSim


@dataclass
class GraphBatchMeta:
    """Metadata mapping graph node indices back to simulator entities."""

    robot_ids: List[int]
    candidate_items: List[BatchItem]
    candidate_bays: List[str]
    idle_mask: torch.Tensor  # [N_r] bool
    avail_mask: torch.Tensor  # [N_t] bool (tasks valid for assignment)
    dt_k: float = 0.1


def _make_hetero_conv(hidden_dim: int, edge_dim: int = 5) -> HeteroConv:
    """Create one edge-conditioned HeteroConv layer."""
    def _gine() -> GINEConv:
        mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        return GINEConv(mlp, edge_dim=edge_dim)

    return HeteroConv(
        {
            ("robot", "near", "robot"): SAGEConv(hidden_dim, hidden_dim),
            ("task", "to_robot", "robot"): _gine(),
            ("roadmap", "hosts", "robot"): SAGEConv(hidden_dim, hidden_dim),
            ("robot", "to_task", "task"): _gine(),
            ("station", "serves", "task"): SAGEConv(hidden_dim, hidden_dim),
            ("robot", "at", "roadmap"): SAGEConv(hidden_dim, hidden_dim),
            ("roadmap", "adj", "roadmap"): SAGEConv(hidden_dim, hidden_dim),
            ("task", "dest", "station"): SAGEConv(hidden_dim, hidden_dim),
        },
        aggr="mean",
    )


def build_hetero_graph(
    sim: "DotWarehouseSim",
    max_tasks: int = 12,
    dt_k: float = 0.1,
    device: Optional[torch.device] = None,
) -> Tuple[HeteroData, GraphBatchMeta]:
    """Construct a PyG HeteroData graph with explicit robot->task edge features."""
    dev = device or torch.device("cpu")
    wm = sim.world_map
    W, H = max(wm.width_m, 1e-3), max(wm.height_m, 1e-3)
    D = math.hypot(W, H)

    states = sim.interpreter.get_states()
    robot_ids = sorted(states.keys())
    n_r = len(robot_ids)

    controller = getattr(sim, "controller", None)
    dc_occ = controller.dc_occupancy() if controller is not None else 0
    dc_load_ratio = min(dc_occ / 2.0, 1.0)
    discharge_per_m = getattr(controller, "discharge_per_m", 0.008) if controller is not None else 0.008

    # 1. Candidate tasks (released PENDING + ASSIGNED to unloaded robots)
    candidate_items: List[BatchItem] = []
    candidate_bays: List[str] = []
    for batch in sim.batch_queue.batches:
        if batch.is_completed:
            continue
        for item in batch.items:
            if item.status == "COMPLETED" or not item.released:
                continue
            bays = sim.inventory.find_bays_for_item(item.item)
            if not bays and item.source_bay:
                bays = [item.source_bay]
            if not bays:
                continue
            best_bay = item.source_bay if item.source_bay in bays else bays[0]
            candidate_items.append(item)
            candidate_bays.append(best_bay)
            if len(candidate_items) >= max_tasks:
                break
        if len(candidate_items) >= max_tasks:
            break

    n_t = len(candidate_items)
    has_dummy_task = n_t == 0

    # 2. Robot node features [N_r, 8]
    r_feats = []
    idle_list = []
    soc_list = []
    for rid in robot_ids:
        st = states[rid]
        assigned_flag = 1.0 if sim.robot_assigned_uid.get(rid) is not None else 0.0
        carrying_flag = 1.0 if st.carrying is not None else 0.0
        soc = controller.get_soc(rid) if controller is not None else 1.0
        is_charging = controller.is_charging(rid) if controller is not None else False
        is_idle = (
            st.carrying is None
            and st.queue_len == 0
            and not is_charging
            and (controller.is_available_for_task(rid) if controller is not None else True)
        )
        idle_list.append(is_idle)
        soc_list.append(soc)
        r_feats.append([
            st.x / W,
            st.y / H,
            st.vx / max(sim.max_speed, 1e-3),
            st.vy / max(sim.max_speed, 1e-3),
            carrying_flag,
            assigned_flag,
            soc,
            1.0 if is_charging else 0.0,
        ])

    # 3. Task node features [max(1, N_t), 7]
    t_feats = []
    avail_list = []
    if has_dummy_task:
        t_feats.append([0.0] * 7)
        avail_list.append(False)
    else:
        for item, bay_id in zip(candidate_items, candidate_bays):
            bx, by = wm.get_node_pos(bay_id)
            dx, dy = wm.get_node_pos(item.at_location)
            is_wave2 = 1.0 if item.wave == 2 else 0.0
            if item.deadline_time is not None:
                slack_norm = max(-1.0, min(1.0, (item.deadline_time - sim.sim_time) / 30.0))
            else:
                slack_norm = 1.0
            t_feats.append([
                bx / W,
                by / H,
                dx / W,
                dy / H,
                is_wave2,
                slack_norm,
                1.0,
            ])
            avail_list.append(item.status == "PENDING" and item.released)

    # 4. Station (intake) node features [K=2, 3]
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

    # Edges: robot <-> robot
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

    # Edges: robot <-> task with 5D explicit edge features
    # [path_dist(robot, bay)/D, path_dist(bay, intake)/D, dc_load_ratio, deadline_slack_norm, soc_after_trip]
    n_t_eff = len(t_feats)
    rt_src, rt_dst, rt_attr = [], [], []
    if has_dummy_task:
        for i in range(n_r):
            rt_src.append(i)
            rt_dst.append(0)
            rt_attr.append([0.0, 0.0, dc_load_ratio, 1.0, soc_list[i]])
    else:
        for i, rid in enumerate(robot_ids):
            rpos = (states[rid].x, states[rid].y)
            soc = soc_list[i]
            for j, (item, bay_id) in enumerate(zip(candidate_items, candidate_bays)):
                bays = sim.inventory.find_bays_for_item(item.item)
                if not bays:
                    bays = [bay_id]
                deliv_pos = wm.get_node_pos(item.at_location)
                best_d_rb = 0.0
                best_d_bi = 0.0
                best_tot = float("inf")
                for b_cand in bays:
                    bpos = wm.get_node_pos(b_cand)
                    d_rb = wm.path_length(rpos, bpos)
                    d_bi = wm.path_length(bpos, deliv_pos)
                    if d_rb + d_bi < best_tot:
                        best_tot = d_rb + d_bi
                        best_d_rb = d_rb
                        best_d_bi = d_bi
                if item.deadline_time is not None:
                    slack = max(-1.0, min(1.0, (item.deadline_time - sim.sim_time) / 30.0))
                else:
                    slack = 1.0
                soc_after = max(0.0, soc - discharge_per_m * (best_d_rb + best_d_bi))
                rt_src.append(i)
                rt_dst.append(j)
                rt_attr.append([
                    min(best_d_rb / D, 2.0),
                    min(best_d_bi / D, 2.0),
                    dc_load_ratio,
                    slack,
                    soc_after,
                ])

    rt_edge_attr = torch.tensor(rt_attr, dtype=torch.float32, device=dev)
    data["robot", "to_task", "task"].edge_index = torch.tensor(
        [rt_src, rt_dst], dtype=torch.long, device=dev
    )
    data["robot", "to_task", "task"].edge_attr = rt_edge_attr
    data["task", "to_robot", "robot"].edge_index = torch.tensor(
        [rt_dst, rt_src], dtype=torch.long, device=dev
    )
    data["task", "to_robot", "robot"].edge_attr = rt_edge_attr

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

    # Edges: task <-> station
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
        idle_mask=torch.tensor(idle_list, dtype=torch.bool, device=dev),
        avail_mask=torch.tensor(avail_list, dtype=torch.bool, device=dev),
        dt_k=dt_k,
    )
    return data, meta


def decode_assignments(
    assign_logits: torch.Tensor,
    idle_mask: torch.Tensor,
    avail_mask: torch.Tensor,
    deterministic: bool = True,
) -> Tuple[Dict[int, int], torch.Tensor, torch.Tensor]:
    """Unified autoregressive masked pointer decoder used identically in BC, PPO, and eval.

    Args:
        assign_logits: [N_r, N_t + 1] where column N_t is NO_OP.
        idle_mask: [N_r] bool mask of robots eligible for assignment.
        avail_mask: [N_t] bool mask of tasks currently available (PENDING & released).
        deterministic: If True, take argmax; else sample from Categorical.

    Returns:
        chosen: Dict[robot_idx, task_idx] (only for assigned tasks, excludes NO_OP)
        total_log_prob: scalar Tensor summing log-probs of all idle robot decisions
        total_entropy: scalar Tensor summing entropies of all idle robot decisions
    """
    n_r, n_cols = assign_logits.shape
    n_t = n_cols - 1
    dev = assign_logits.device

    taken = (~avail_mask).clone()  # [N_t] True if unavailable or already claimed
    probs = F.softmax(assign_logits[:, :n_t], dim=-1)
    max_probs, _ = probs.max(dim=-1)
    order = torch.argsort(max_probs, descending=True).tolist()

    chosen: Dict[int, int] = {}
    log_probs: List[torch.Tensor] = []
    entropies: List[torch.Tensor] = []

    for r_idx in order:
        if not bool(idle_mask[r_idx].item()):
            continue

        row = assign_logits[r_idx].clone()
        avail_here = ~taken
        has_avail = bool(avail_here.any().item())

        # Mask unavailable/claimed tasks with -1e9
        row[:n_t] = torch.where(avail_here, row[:n_t], torch.full_like(row[:n_t], -1e9))
        if has_avail:
            row[n_t] = -1e9  # Force assignment when available tasks exist

        dist = torch.distributions.Categorical(logits=row)
        if deterministic:
            action = torch.argmax(row)
        else:
            action = dist.sample()

        log_probs.append(dist.log_prob(action))
        entropies.append(dist.entropy())

        t_idx = int(action.item())
        if t_idx < n_t and not bool(taken[t_idx].item()):
            chosen[r_idx] = t_idx
            taken[t_idx] = True

    if log_probs:
        total_lp = torch.stack(log_probs).sum()
        total_ent = torch.stack(entropies).sum()
    else:
        total_lp = torch.zeros((), device=dev)
        total_ent = torch.zeros((), device=dev)

    return chosen, total_lp, total_ent


class SGNNOrchestratorNet(nn.Module):
    """CT-LIF Spiking HeteroGNN Orchestrator (v0.5)."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_substeps: int = 4,
        beta: float = 0.85,
        tau_mem: float = 5.0,
        target_spike_rate: float = 0.15,
        persistence_mode: str = "ct_decay",
    ):
        super().__init__()
        if persistence_mode not in ("ct_decay", "reset", "no_decay"):
            raise ValueError(f"Unknown persistence_mode: {persistence_mode}")
        self.hidden_dim = hidden_dim
        self.num_substeps = num_substeps
        self.tau_mem = tau_mem
        self.target_spike_rate = target_spike_rate
        self.persistence_mode = persistence_mode

        # Node encoders
        self.enc_robot = nn.Linear(8, hidden_dim)
        self.enc_task = nn.Linear(7, hidden_dim)
        self.enc_station = nn.Linear(3, hidden_dim)
        self.enc_roadmap = nn.Linear(3, hidden_dim)

        # 2-layer edge-conditioned HeteroGNN
        self.conv1 = _make_hetero_conv(hidden_dim, edge_dim=5)
        self.conv2 = _make_hetero_conv(hidden_dim, edge_dim=5)

        spike_grad = surrogate.atan(alpha=2.0)
        self.lif1_robot = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)
        self.lif1_task = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)
        self.lif1_station = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)
        self.lif1_roadmap = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)

        self.lif2_robot = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)
        self.lif2_task = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)
        self.lif2_station = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)
        self.lif2_roadmap = snn.Leaky(beta=beta, spike_grad=spike_grad, reset_mechanism="subtract", init_hidden=False)

        # Pointer scorer MLP: [rate_r[i], rate_t[j], edge_feat[i, j]] -> logit
        self.pointer_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 5, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.noop_logit = nn.Parameter(torch.zeros(1))

        # Persistent membranes ONLY on fixed nodes (robot N=6, station/intake K=2)
        self.mem1_robot: Optional[torch.Tensor] = None
        self.mem2_robot: Optional[torch.Tensor] = None
        self.mem1_station: Optional[torch.Tensor] = None
        self.mem2_station: Optional[torch.Tensor] = None

    def reset_membrane(self) -> None:
        """Reset persistent membranes ONLY on env.reset()."""
        self.mem1_robot = None
        self.mem2_robot = None
        self.mem1_station = None
        self.mem2_station = None

    def detach_membrane(self) -> None:
        """Detach persistent membranes at truncated BPTT chunk boundaries."""
        for attr in ("mem1_robot", "mem2_robot", "mem1_station", "mem2_station"):
            t = getattr(self, attr)
            if t is not None:
                setattr(self, attr, t.detach())

    def forward(
        self,
        data: HeteroData,
        dt_k: float = 0.1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass over T_sub spiking substeps with static input re-injection.

        Returns:
            assign_logits: [N_r, N_t + 1]
            homeo_loss: scalar (mean_rate - target_spike_rate)^2
            mean_rate: scalar mean firing rate across all nodes and substeps
        """
        enc_x = {
            "robot": F.silu(self.enc_robot(data["robot"].x)),
            "task": F.silu(self.enc_task(data["task"].x)),
            "station": F.silu(self.enc_station(data["station"].x)),
            "roadmap": F.silu(self.enc_roadmap(data["roadmap"].x)),
        }

        n_r = enc_x["robot"].size(0)
        n_t = enc_x["task"].size(0)
        n_s = enc_x["station"].size(0)
        n_m = enc_x["roadmap"].size(0)
        dev = enc_x["robot"].device

        # Continuous-time decay on persistent fixed-node membranes
        if self.persistence_mode == "reset":
            m1_r = torch.zeros(n_r, self.hidden_dim, device=dev)
            m2_r = torch.zeros(n_r, self.hidden_dim, device=dev)
            m1_s = torch.zeros(n_s, self.hidden_dim, device=dev)
            m2_s = torch.zeros(n_s, self.hidden_dim, device=dev)
        else:
            if self.persistence_mode == "no_decay":
                decay: float | torch.Tensor = 1.0
            elif isinstance(dt_k, torch.Tensor):
                decay = torch.exp(-torch.clamp(dt_k, min=0.0) / self.tau_mem)
            else:
                decay = math.exp(-max(0.0, float(dt_k)) / self.tau_mem)

            if self.mem1_robot is None or self.mem1_robot.size(0) != n_r:
                m1_r = torch.zeros(n_r, self.hidden_dim, device=dev)
                m2_r = torch.zeros(n_r, self.hidden_dim, device=dev)
            else:
                m1_r = self.mem1_robot * decay
                m2_r = self.mem2_robot * decay

            if self.mem1_station is None or self.mem1_station.size(0) != n_s:
                m1_s = torch.zeros(n_s, self.hidden_dim, device=dev)
                m2_s = torch.zeros(n_s, self.hidden_dim, device=dev)
            else:
                m1_s = self.mem1_station * decay
                m2_s = self.mem2_station * decay

        # Ephemeral task & roadmap membranes ALWAYS start at zero
        m1_t = torch.zeros(n_t, self.hidden_dim, device=dev)
        m2_t = torch.zeros(n_t, self.hidden_dim, device=dev)
        m1_m = torch.zeros(n_m, self.hidden_dim, device=dev)
        m2_m = torch.zeros(n_m, self.hidden_dim, device=dev)

        edge_attr_dict = {
            ("robot", "to_task", "task"): data["robot", "to_task", "task"].edge_attr,
            ("task", "to_robot", "robot"): data["task", "to_robot", "robot"].edge_attr,
        }

        spk_r_acc = torch.zeros(n_r, self.hidden_dim, device=dev)
        spk_t_acc = torch.zeros(n_t, self.hidden_dim, device=dev)
        spk_s_acc = torch.zeros(n_s, self.hidden_dim, device=dev)
        spk_m_acc = torch.zeros(n_m, self.hidden_dim, device=dev)

        cur_in = enc_x
        for _ in range(self.num_substeps):
            h1 = self.conv1(cur_in, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
            s1_r, m1_r = self.lif1_robot(enc_x["robot"] + h1["robot"], m1_r)
            s1_t, m1_t = self.lif1_task(enc_x["task"] + h1["task"], m1_t)
            s1_s, m1_s = self.lif1_station(enc_x["station"] + h1["station"], m1_s)
            s1_m, m1_m = self.lif1_roadmap(enc_x["roadmap"] + h1["roadmap"], m1_m)

            s1_dict = {"robot": s1_r, "task": s1_t, "station": s1_s, "roadmap": s1_m}
            h2 = self.conv2(s1_dict, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
            s2_r, m2_r = self.lif2_robot(enc_x["robot"] + h2["robot"], m2_r)
            s2_t, m2_t = self.lif2_task(enc_x["task"] + h2["task"], m2_t)
            s2_s, m2_s = self.lif2_station(enc_x["station"] + h2["station"], m2_s)
            s2_m, m2_m = self.lif2_roadmap(enc_x["roadmap"] + h2["roadmap"], m2_m)

            spk_r_acc = spk_r_acc + s2_r
            spk_t_acc = spk_t_acc + s2_t
            spk_s_acc = spk_s_acc + s2_s
            spk_m_acc = spk_m_acc + s2_m

            cur_in = {"robot": s2_r, "task": s2_t, "station": s2_s, "roadmap": s2_m}

        # Persist fixed-node membranes
        self.mem1_robot = m1_r
        self.mem2_robot = m2_r
        self.mem1_station = m1_s
        self.mem2_station = m2_s

        rate_r = spk_r_acc / self.num_substeps
        rate_t = spk_t_acc / self.num_substeps
        rate_s = spk_s_acc / self.num_substeps
        rate_m = spk_m_acc / self.num_substeps

        mean_rate = (rate_r.mean() + rate_t.mean() + rate_s.mean() + rate_m.mean()) / 4.0
        homeo_loss = (mean_rate - self.target_spike_rate) ** 2

        # Pointer scorer MLP with explicit 5D edge features
        edge_feat = data["robot", "to_task", "task"].edge_attr.view(n_r, n_t, 5)
        r_exp = rate_r.unsqueeze(1).expand(n_r, n_t, self.hidden_dim)
        t_exp = rate_t.unsqueeze(0).expand(n_r, n_t, self.hidden_dim)
        pair_in = torch.cat([r_exp, t_exp, edge_feat], dim=-1)
        pair_logits = self.pointer_mlp(pair_in).squeeze(-1)  # [N_r, N_t]
        noop_col = self.noop_logit.expand(n_r, 1)
        assign_logits = torch.cat([pair_logits, noop_col], dim=-1)

        return assign_logits, homeo_loss, mean_rate


class DenseGNNOrchestratorNet(nn.Module):
    """Non-spiking SiLU HeteroGNN ablation with identical graph schema & decoder."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.enc_robot = nn.Linear(8, hidden_dim)
        self.enc_task = nn.Linear(7, hidden_dim)
        self.enc_station = nn.Linear(3, hidden_dim)
        self.enc_roadmap = nn.Linear(3, hidden_dim)

        self.conv1 = _make_hetero_conv(hidden_dim, edge_dim=5)
        self.conv2 = _make_hetero_conv(hidden_dim, edge_dim=5)

        self.pointer_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 5, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.noop_logit = nn.Parameter(torch.zeros(1))

    def reset_membrane(self) -> None:
        pass

    def detach_membrane(self) -> None:
        pass

    def forward(
        self,
        data: HeteroData,
        dt_k: float = 0.1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_x = {
            "robot": F.silu(self.enc_robot(data["robot"].x)),
            "task": F.silu(self.enc_task(data["task"].x)),
            "station": F.silu(self.enc_station(data["station"].x)),
            "roadmap": F.silu(self.enc_roadmap(data["roadmap"].x)),
        }
        edge_attr_dict = {
            ("robot", "to_task", "task"): data["robot", "to_task", "task"].edge_attr,
            ("task", "to_robot", "robot"): data["task", "to_robot", "robot"].edge_attr,
        }
        h1 = self.conv1(enc_x, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
        z1 = {k: F.silu(enc_x[k] + h1[k]) for k in enc_x}
        h2 = self.conv2(z1, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
        z2 = {k: F.silu(enc_x[k] + h2[k]) for k in enc_x}

        n_r = z2["robot"].size(0)
        n_t = z2["task"].size(0)
        dev = z2["robot"].device

        edge_feat = data["robot", "to_task", "task"].edge_attr.view(n_r, n_t, 5)
        r_exp = z2["robot"].unsqueeze(1).expand(n_r, n_t, self.hidden_dim)
        t_exp = z2["task"].unsqueeze(0).expand(n_r, n_t, self.hidden_dim)
        pair_in = torch.cat([r_exp, t_exp, edge_feat], dim=-1)
        pair_logits = self.pointer_mlp(pair_in).squeeze(-1)
        noop_col = self.noop_logit.expand(n_r, 1)
        assign_logits = torch.cat([pair_logits, noop_col], dim=-1)

        zero = torch.zeros((), device=dev)
        one = torch.ones((), device=dev)
        return assign_logits, zero, one


class NonSpikingCriticNet(nn.Module):
    """Decoupled float32 non-spiking centralized critic for Semi-MDP PPO."""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.enc_robot = nn.Linear(8, hidden_dim)
        self.enc_task = nn.Linear(7, hidden_dim)
        self.enc_station = nn.Linear(3, hidden_dim)
        self.enc_roadmap = nn.Linear(3, hidden_dim)

        self.conv1 = _make_hetero_conv(hidden_dim, edge_dim=5)
        self.conv2 = _make_hetero_conv(hidden_dim, edge_dim=5)

        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: HeteroData) -> torch.Tensor:
        enc_x = {
            "robot": F.silu(self.enc_robot(data["robot"].x)),
            "task": F.silu(self.enc_task(data["task"].x)),
            "station": F.silu(self.enc_station(data["station"].x)),
            "roadmap": F.silu(self.enc_roadmap(data["roadmap"].x)),
        }
        edge_attr_dict = {
            ("robot", "to_task", "task"): data["robot", "to_task", "task"].edge_attr,
            ("task", "to_robot", "robot"): data["task", "to_robot", "robot"].edge_attr,
        }
        h1 = self.conv1(enc_x, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
        z1 = {k: F.silu(enc_x[k] + h1[k]) for k in enc_x}
        h2 = self.conv2(z1, data.edge_index_dict, edge_attr_dict=edge_attr_dict)
        z2 = {k: F.silu(enc_x[k] + h2[k]) for k in enc_x}

        g = torch.cat([
            z2["robot"].mean(dim=0),
            z2["task"].mean(dim=0),
            z2["station"].mean(dim=0),
        ], dim=-1)
        return self.value_head(g)


class SGNNOrchestratorPolicy:
    """Runtime orchestrator wrapping SGNNOrchestratorNet or DenseGNNOrchestratorNet."""

    def __init__(
        self,
        model: nn.Module,
        device: Optional[torch.device] = None,
        deterministic: bool = True,
    ):
        self.model = model
        self.device = device or next(model.parameters()).device
        self.deterministic = deterministic
        self.last_mean_rate: float = 0.0

    def reset(self) -> None:
        self.model.reset_membrane()
        self.last_mean_rate = 0.0

    @torch.inference_mode()
    def step_orchestrate(self, sim: "DotWarehouseSim", dt_k: float = 0.1) -> None:
        is_cuda = self.device.type == "cuda"
        # Build tiny graph on CPU and transfer once to avoid ~14 per-tensor H2D launches
        data, meta = build_hetero_graph(
            sim,
            dt_k=dt_k,
            device=torch.device("cpu") if is_cuda else self.device,
        )
        if len(meta.candidate_items) == 0 or not bool(meta.avail_mask.any().item()):
            return

        if is_cuda:
            data = data.to(self.device, non_blocking=True)

        assign_logits, _, mean_rate = self.model(data, dt_k=dt_k)
        self.last_mean_rate = float(mean_rate.item())

        # Decode the small [N_r, N_t+1] logits tensor on CPU to avoid ~25 CUDA syncs
        logits_dec = assign_logits.detach().cpu() if is_cuda else assign_logits
        chosen, _, _ = decode_assignments(
            logits_dec,
            meta.idle_mask,
            meta.avail_mask,
            deterministic=self.deterministic,
        )
        for r_idx, t_idx in chosen.items():
            rid = meta.robot_ids[r_idx]
            item = meta.candidate_items[t_idx]
            bay_id = meta.candidate_bays[t_idx]
            sim.assign_task(rid, item.item_uid, bay_id, item.at_location)
