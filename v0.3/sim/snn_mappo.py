"""PopSAN (Population-encoded Spiking Actor Network) + CTDE MAPPO & Behavior Cloning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from .orchestrator import RobotTaskState
from .simulation import WarehouseSimulation


def configure_hardware() -> None:
    """Enforce TF32 and high matmul precision for Ampere/Blackwell Tensor Cores."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


configure_hardware()


class ATanSurrogate(torch.autograd.Function):
    """Smooth arc-tangent surrogate gradient for Heaviside spike emission."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = float(alpha)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        x_f = x.float()
        denom = 1.0 + (math.pi * 0.5 * alpha * x_f).square()
        grad = (alpha * 0.5) / denom
        return grad_output * grad.to(grad_output.dtype), None


class FastSigmoidSurrogate(torch.autograd.Function):
    """Fast-sigmoid surrogate gradient for Heaviside spike emission."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float = 10.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.scale = float(scale)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        (x,) = ctx.saved_tensors
        scale = ctx.scale
        x_f = x.float()
        grad = 1.0 / (1.0 + (scale * x_f).abs()).square()
        return grad_output * grad.to(grad_output.dtype), None


def _spike_fn(x: torch.Tensor, surrogate: str = "atan", alpha: float = 2.0) -> torch.Tensor:
    if surrogate == "fast_sigmoid":
        return FastSigmoidSurrogate.apply(x, alpha)
    return ATanSurrogate.apply(x, alpha)


class PopEncoder(nn.Module):
    """Gaussian receptive-field population encoder mapping (..., D) -> (..., D * pop_size)."""

    def __init__(
        self,
        obs_dim: int = 48,
        pop_size: int = 4,
        sigma: Optional[float] = None,
        learnable: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_size = pop_size
        centers = torch.linspace(-1.0, 1.0, pop_size, dtype=torch.float32).unsqueeze(0).expand(obs_dim, pop_size).clone()
        sigma_val = sigma if sigma is not None else (2.0 / max(pop_size, 1))
        sigmas = torch.full((obs_dim, pop_size), float(sigma_val), dtype=torch.float32)

        if learnable:
            self.centers = nn.Parameter(centers)
            self.log_sigma = nn.Parameter(torch.log(sigmas))
        else:
            self.register_buffer("centers", centers)
            self.register_buffer("log_sigma", torch.log(sigmas))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., obs_dim)
        sigma = torch.exp(self.log_sigma).clamp(min=1e-3)
        diff = x.unsqueeze(-1) - self.centers
        pop = torch.exp(-0.5 * (diff / sigma).square())
        return pop.reshape(*x.shape[:-1], self.obs_dim * self.pop_size)


class LIFLayer(nn.Module):
    """Feedforward Leaky Integrate-and-Fire layer with learnable sigmoid-parameterized beta."""

    def __init__(
        self,
        size: int,
        init_beta_raw: float = 1.1,
        v_th: float = 0.5,
        surrogate: str = "atan",
        alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.size = size
        self.beta_raw = nn.Parameter(torch.full((size,), float(init_beta_raw), dtype=torch.float32))
        self.v_th = float(v_th)
        self.surrogate = surrogate
        self.alpha = float(alpha)

    def forward_step(self, current: torch.Tensor, mem: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        beta = torch.sigmoid(self.beta_raw).to(mem.dtype)
        mem_next = beta * mem + current
        spk = _spike_fn(mem_next - self.v_th, self.surrogate, self.alpha)
        mem_next = mem_next - spk * self.v_th
        return spk, mem_next


class RecLIFLayer(nn.Module):
    """Recurrent Leaky Integrate-and-Fire layer with learnable beta and recurrent synapse."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        init_beta_raw: float = 1.1,
        v_th: float = 0.5,
        surrogate: str = "atan",
        alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_features = hidden_features
        self.fc_in = nn.Linear(in_features, hidden_features)
        self.fc_rec = nn.Linear(hidden_features, hidden_features, bias=False)
        self.beta_raw = nn.Parameter(torch.full((hidden_features,), float(init_beta_raw), dtype=torch.float32))
        self.v_th = float(v_th)
        self.surrogate = surrogate
        self.alpha = float(alpha)

    def forward_step(
        self,
        spk_in: torch.Tensor,
        mem: torch.Tensor,
        spk_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        beta = torch.sigmoid(self.beta_raw).to(mem.dtype)
        cur = self.fc_in(spk_in) + self.fc_rec(spk_prev)
        mem_next = beta * mem + cur
        spk = _spike_fn(mem_next - self.v_th, self.surrogate, self.alpha)
        mem_next = mem_next - spk * self.v_th
        return spk, mem_next


class PopSANActor(nn.Module):
    """Decentralized Population-coded Spiking Actor Network with persistent membrane state."""

    def __init__(
        self,
        obs_dim: int = 48,
        pop_size: int = 4,
        hidden_dim: int = 128,
        out_pop: int = 8,
        substeps: int = 4,
        max_v: float = 0.55,
        max_w: float = 2.80,
        surrogate: str = "atan",
        alpha: float = 2.0,
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_size = pop_size
        self.hidden_dim = hidden_dim
        self.out_pop = out_pop
        self.substeps = substeps
        self.max_v = float(max_v)
        self.max_w = float(max_w)
        self.use_bf16 = use_bf16

        self.encoder = PopEncoder(obs_dim=obs_dim, pop_size=pop_size)
        self.fc_in = nn.Linear(obs_dim * pop_size, hidden_dim)
        self.lif1 = LIFLayer(hidden_dim, surrogate=surrogate, alpha=alpha)
        self.rec_lif2 = RecLIFLayer(hidden_dim, hidden_dim, surrogate=surrogate, alpha=alpha)
        self.fc_out = nn.Linear(hidden_dim, 2 * out_pop)

        out_centers = torch.linspace(-1.0, 1.0, out_pop, dtype=torch.float32)
        self.register_buffer("out_centers", out_centers)

        self.log_std = nn.Parameter(torch.zeros(2, dtype=torch.float32))

    def init_state(
        self,
        batch_size: int,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return zeroed persistent state (mem1, mem2, spk2) for a batch."""
        dev = device if device is not None else next(self.parameters()).device
        mem1 = torch.zeros((batch_size, self.hidden_dim), device=dev, dtype=dtype)
        mem2 = torch.zeros((batch_size, self.hidden_dim), device=dev, dtype=dtype)
        spk2 = torch.zeros((batch_size, self.hidden_dim), device=dev, dtype=dtype)
        return (mem1, mem2, spk2)

    @staticmethod
    def reset_state_on_done(
        state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        done: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero out membrane potentials and spikes for batch elements where done is True."""
        mem1, mem2, spk2 = state
        keep = (1.0 - done.to(mem1.dtype)).unsqueeze(-1)
        return (mem1 * keep, mem2 * keep, spk2 * keep)

    def forward_step(
        self,
        obs: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        done: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Run `substeps` LIF ticks for one simulation step, returning (mu [B, 2], next_state)."""
        mem1, mem2, spk2 = state
        if done is not None:
            mem1, mem2, spk2 = self.reset_state_on_done((mem1, mem2, spk2), done)

        pop_in = self.encoder(obs)
        cur1 = self.fc_in(pop_in)

        spk2_acc = torch.zeros_like(spk2)
        for _ in range(self.substeps):
            spk1, mem1 = self.lif1.forward_step(cur1, mem1)
            spk2, mem2 = self.rec_lif2.forward_step(spk1, mem2, spk2)
            spk2_acc = spk2_acc + spk2

        rates = spk2_acc / float(self.substeps)
        logits = self.fc_out(rates).view(*obs.shape[:-1], 2, self.out_pop)
        probs = F.softmax(logits.float(), dim=-1)
        decoded = (probs * self.out_centers.float()).sum(dim=-1)

        mu_v = decoded[..., 0] * self.max_v
        mu_w = decoded[..., 1] * self.max_w
        mu = torch.stack([mu_v, mu_w], dim=-1)
        return mu, (mem1, mem2, spk2)

    def _get_std(self) -> torch.Tensor:
        return torch.exp(self.log_std.float().clamp(-5.0, 1.0))

    def act(
        self,
        obs: torch.Tensor,
        state_tuple: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Sample (or take mean) action for a single step with bfloat16 autocast if enabled."""
        squeeze = obs.dim() == 1
        if squeeze:
            obs = obs.unsqueeze(0)

        autocast_enabled = self.use_bf16 and obs.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            mu, next_state = self.forward_step(obs, state_tuple)

        mu_f = mu.float()
        std = self._get_std()
        dist = Normal(mu_f, std)
        action = mu_f if deterministic else dist.rsample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        next_state = (next_state[0].float(), next_state[1].float(), next_state[2].float())
        if squeeze:
            return action.squeeze(0), log_prob.squeeze(0), next_state
        return action, log_prob, next_state

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,
        act_seq: torch.Tensor,
        init_state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        done_seq: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Unroll sequence (T, B, obs_dim) for Truncated BPTT, returning (log_probs, entropy, final_state)."""
        T = obs_seq.shape[0]
        state = init_state
        mus: List[torch.Tensor] = []

        autocast_enabled = self.use_bf16 and obs_seq.is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
            for t in range(T):
                mu_t, state = self.forward_step(obs_seq[t], state)
                mus.append(mu_t)
                if done_seq is not None:
                    state = self.reset_state_on_done(state, done_seq[t])

        mu_seq = torch.stack(mus, dim=0).float()
        std = self._get_std()
        dist = Normal(mu_seq, std)
        log_probs = dist.log_prob(act_seq.float()).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        final_state = (state[0].float(), state[1].float(), state[2].float())
        return log_probs, entropy, final_state


class CentralizedCritic(nn.Module):
    """Non-spiking centralized value network in float32, conditioned on robot_id.

    Without robot_id conditioning, all robots get the same scalar V(s_t) despite
    per-robot rewards. Fix: prepend a one-hot robot_id vector to the state.
    """

    def __init__(self, state_dim: int = 64, hidden_dim: int = 256, num_robots: int = 6) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.num_robots = num_robots
        # State: [global_state(64) + robot_id_onehot(6)] = 70 dims
        self.net = nn.Sequential(
            nn.Linear(state_dim + num_robots, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, robot_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass.

        Args:
            state: [B, state_dim] global state
            robot_id: [B] integer robot indices (0..num_robots-1). If None, uses zeros.
        """
        if robot_id is not None:
            one_hot = F.one_hot(robot_id, num_classes=self.num_robots).float()
            state = torch.cat([state.float(), one_hot], dim=-1)
        else:
            state = state.float()
        return self.net(state)


def _build_robot_obs_48(sim: WarehouseSimulation, robot_id: str) -> np.ndarray:
    """Convert a robot's state in WarehouseSimulation into a normalized 48-dim observation vector."""
    robot = sim.robots[robot_id]
    a = sim.orchestrator.assignments[robot_id]
    obs = np.zeros(48, dtype=np.float32)

    # [0:5] Ultrasonic rays normalized to [0, 1] (1 = close obstacle, 0 = clear)
    us = robot.last_ultrasonic
    if us is not None and len(us.rays) >= 5:
        rays = np.asarray(us.rays[:5], dtype=np.float32)
    else:
        rays = np.full(5, robot.us_max_range, dtype=np.float32)
    obs[0:5] = np.clip(1.0 - rays / max(robot.us_max_range, 1e-6), 0.0, 1.0)
    obs[5] = float(np.min(obs[0:5]))

    # [6:11] Goal / waypoint geometry
    target = a.waypoints[0] if a.waypoints else None
    if target is not None:
        dx = target[0] - robot.x
        dy = target[1] - robot.y
        dist = math.hypot(dx, dy)
        ang = (math.atan2(dy, dx) - robot.theta + math.pi) % (2.0 * math.pi) - math.pi
        obs[6] = math.sin(ang)
        obs[7] = math.cos(ang)
        obs[8] = math.tanh(dist * 0.5)
        obs[9] = 1.0
        obs[10] = float(np.clip(dx / 5.0, -1.0, 1.0))
        obs[11] = float(np.clip(dy / 5.0, -1.0, 1.0))

    # [12:18] Ego kinematics & pose
    obs[12] = float(np.clip(robot.v / robot.max_linear_vel, -1.0, 1.0))
    obs[13] = float(np.clip(robot.w / robot.max_angular_vel, -1.0, 1.0))
    obs[14] = math.sin(robot.theta)
    obs[15] = math.cos(robot.theta)
    obs[16] = float(np.clip((robot.x / max(sim.world_map.width_m, 1e-6)) * 2.0 - 1.0, -1.0, 1.0))
    obs[17] = float(np.clip((robot.y / max(sim.world_map.height_m, 1e-6)) * 2.0 - 1.0, -1.0, 1.0))

    # [18:24] Task state one-hot
    state_list = list(RobotTaskState)
    if a.state in state_list:
        idx = state_list.index(a.state)
        if idx < 6:
            obs[18 + idx] = 1.0

    # [24:36] Up to 4 nearest neighbor robots (rel_x, rel_y, rel_dist)
    neighbors: List[Tuple[float, float, float]] = []
    for other_id, other in sim.robots.items():
        if other_id == robot_id:
            continue
        ndx = other.x - robot.x
        ndy = other.y - robot.y
        ndist = math.hypot(ndx, ndy)
        neighbors.append((ndist, ndx, ndy))
    neighbors.sort(key=lambda item: item[0])
    for k, (ndist, ndx, ndy) in enumerate(neighbors[:4]):
        base = 24 + k * 3
        obs[base] = float(np.clip(ndx / 2.0, -1.0, 1.0))
        obs[base + 1] = float(np.clip(ndy / 2.0, -1.0, 1.0))
        obs[base + 2] = float(np.clip(1.0 - ndist / 2.0, 0.0, 1.0))

    # [36:40] Wall proximity (left, right, bottom, top)
    obs[36] = float(np.clip(1.0 - robot.x / 1.0, 0.0, 1.0))
    obs[37] = float(np.clip(1.0 - (sim.world_map.width_m - robot.x) / 1.0, 0.0, 1.0))
    obs[38] = float(np.clip(1.0 - robot.y / 1.0, 0.0, 1.0))
    obs[39] = float(np.clip(1.0 - (sim.world_map.height_m - robot.y) / 1.0, 0.0, 1.0))

    # [40:48] Collision & auxiliary features
    obs[40] = 1.0 if robot.in_collision else 0.0
    obs[41] = float(min(len(a.waypoints), 5) / 5.0)
    return obs


class BCTrainer:
    """Stage 1 Behavior Cloning trainer from GreedyOrchestrator + WarehouseSimulation."""

    @staticmethod
    def collect_greedy_expert_data(
        seeds: Sequence[int] = (1, 2, 3, 4),
        max_steps: int = 120,
        dt: float = 0.05,
        num_docked_robots: int = 4,
        num_random_robots: int = 2,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Collect (obs_seqs [T, B, 48], act_seqs [T, B, 2]) from GreedyOrchestrator."""
        all_obs_trajs: List[np.ndarray] = []
        all_act_trajs: List[np.ndarray] = []

        for seed in seeds:
            sim = WarehouseSimulation(
                num_docked_robots=num_docked_robots,
                num_random_robots=num_random_robots,
                seed=int(seed),
            )
            robot_ids = sorted(sim.robots.keys())
            ep_obs: Dict[str, List[np.ndarray]] = {rid: [] for rid in robot_ids}
            ep_act: Dict[str, List[np.ndarray]] = {rid: [] for rid in robot_ids}

            for _ in range(max_steps):
                for rid in robot_ids:
                    ep_obs[rid].append(_build_robot_obs_48(sim, rid))
                sim.step(dt=dt)
                for rid in robot_ids:
                    r = sim.robots[rid]
                    ep_act[rid].append(np.array([r.v, r.w], dtype=np.float32))

            for rid in robot_ids:
                all_obs_trajs.append(np.stack(ep_obs[rid], axis=0))
                all_act_trajs.append(np.stack(ep_act[rid], axis=0))

        # Shape: (T, B, D)
        obs_seqs = torch.from_numpy(np.stack(all_obs_trajs, axis=1))
        act_seqs = torch.from_numpy(np.stack(all_act_trajs, axis=1))
        return obs_seqs, act_seqs

    @staticmethod
    def train_bc(
        actor: PopSANActor,
        obs_seqs: torch.Tensor,
        act_seqs: torch.Tensor,
        epochs: int = 10,
        lr: float = 1e-3,
        chunk_len: int = 24,
        device: Optional[torch.device | str] = None,
    ) -> Dict[str, Any]:
        """Train PopSANActor with supervised MSE loss on (mu_v, mu_w) via Truncated BPTT."""
        dev = torch.device(device) if device is not None else next(actor.parameters()).device
        actor = actor.to(dev)
        obs_seqs = obs_seqs.to(dev)
        act_seqs = act_seqs.to(dev)

        T, B, _ = obs_seqs.shape
        optimizer = torch.optim.Adam(actor.parameters(), lr=lr)
        losses: List[float] = []

        actor.train()
        for _ in range(epochs):
            state = actor.init_state(B, device=dev)
            epoch_loss = 0.0
            n_chunks = 0

            for start in range(0, T, chunk_len):
                end = min(start + chunk_len, T)
                # Detach hidden state at chunk boundaries for Truncated BPTT
                state = (state[0].detach(), state[1].detach(), state[2].detach())

                optimizer.zero_grad(set_to_none=True)
                autocast_enabled = actor.use_bf16 and dev.type == "cuda"
                mus: List[torch.Tensor] = []
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
                    for t in range(start, end):
                        mu_t, state = actor.forward_step(obs_seqs[t], state)
                        mus.append(mu_t)

                pred_mu = torch.stack(mus, dim=0).float()
                loss = F.mse_loss(pred_mu, act_seqs[start:end].float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                optimizer.step()

                epoch_loss += float(loss.item())
                n_chunks += 1

            losses.append(epoch_loss / max(n_chunks, 1))

        return {
            "initial_loss": losses[0] if losses else 0.0,
            "final_loss": losses[-1] if losses else 0.0,
            "losses": losses,
        }


@dataclass
class MAPPOConfig:
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    actor_lr: float = 3e-4
    critic_lr: float = 1e-3
    max_grad_norm: float = 0.5
    chunk_len: int = 24
    ppo_epochs: int = 4
    use_bf16: bool = True


class MAPPOTrainer:
    """Stage 2 CTDE MAPPO trainer with Truncated BPTT for PopSANActor + CentralizedCritic."""

    def __init__(
        self,
        actor: PopSANActor,
        critic: CentralizedCritic,
        config: Optional[MAPPOConfig] = None,
        device: Optional[torch.device | str] = None,
        num_robots: int = 6,
    ) -> None:
        self.config = config or MAPPOConfig()
        self.num_robots = num_robots
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device).float()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr)

    @staticmethod
    def compute_gae(
        rewards: torch.Tensor,
        values: torch.Tensor,
        dones: torch.Tensor,
        next_value: torch.Tensor,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute Generalized Advantage Estimation (T, B) in float32."""
        T, B = rewards.shape
        rewards_f = rewards.float()
        values_f = values.float()
        dones_f = dones.float()
        next_val = next_value.float()

        advantages = torch.zeros((T, B), device=rewards.device, dtype=torch.float32)
        gae = torch.zeros((B,), device=rewards.device, dtype=torch.float32)

        for t in reversed(range(T)):
            not_done = 1.0 - dones_f[t]
            v_next = next_val if t == T - 1 else values_f[t + 1]
            delta = rewards_f[t] + gamma * v_next * not_done - values_f[t]
            gae = delta + gamma * gae_lambda * not_done * gae
            advantages[t] = gae

        returns = advantages + values_f
        return advantages, returns

    def update(self, rollout: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Perform PPO + Truncated BPTT update over a collected rollout batch."""
        obs = rollout["obs"].to(self.device)
        state = rollout["state"].to(self.device)
        actions = rollout["actions"].to(self.device)
        old_log_probs = rollout["old_log_probs"].to(self.device).float()
        rewards = rollout["rewards"].to(self.device)
        dones = rollout["dones"].to(self.device)
        values = rollout["values"].to(self.device)
        next_value = rollout["next_value"].to(self.device)

        T, B, _ = obs.shape
        with torch.no_grad():
            advantages, returns = self.compute_gae(
                rewards,
                values,
                dones,
                next_value,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        total_pi_loss = 0.0
        total_v_loss = 0.0
        total_ent = 0.0
        n_updates = 0

        self.actor.train()
        self.critic.train()

        for _ in range(self.config.ppo_epochs):
            actor_state = self.actor.init_state(B, device=self.device)
            for start in range(0, T, self.config.chunk_len):
                end = min(start + self.config.chunk_len, T)
                actor_state = (
                    actor_state[0].detach(),
                    actor_state[1].detach(),
                    actor_state[2].detach(),
                )

                new_log_probs, entropy, actor_state = self.actor.evaluate_sequence(
                    obs[start:end],
                    actions[start:end],
                    actor_state,
                    done_seq=dones[start:end],
                )

                ratio = torch.exp(new_log_probs - old_log_probs[start:end])
                adv_chunk = advantages[start:end]
                surr1 = ratio * adv_chunk
                surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_chunk
                policy_loss = -torch.min(surr1, surr2).mean()
                ent_mean = entropy.mean()

                robot_ids = (torch.arange(state[start:end].shape[0], device=self.device) % self.num_robots).long()
                pred_values = self.critic(state[start:end], robot_ids).squeeze(-1)
                value_loss = F.mse_loss(pred_values, returns[start:end])

                loss = policy_loss + self.config.vf_coef * value_loss - self.config.ent_coef * ent_mean

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.actor_opt.step()
                self.critic_opt.step()

                total_pi_loss += float(policy_loss.item())
                total_v_loss += float(value_loss.item())
                total_ent += float(ent_mean.item())
                n_updates += 1

        denom = max(n_updates, 1)
        return {
            "policy_loss": total_pi_loss / denom,
            "value_loss": total_v_loss / denom,
            "entropy": total_ent / denom,
        }


# ==============================================================================
# TA-SNN: Temporal-Attention SNN (Feedforward with History)
# ==============================================================================

class TASNNActor(nn.Module):
    """Feedforward SNN actor with temporal context via observation history.
    
    Key design: NO persistent membrane state. Policy is purely Markovian
    (depends only on current obs + recent history), making it stable under
    PPO updates. Temporal memory comes from stacking recent observations,
    not from recurrent membrane dynamics.
    
    Architecture:
        obs_t, obs_{t-1}, ..., obs_{t-history+1}
        → PopEncoder (per timestep) → mean pool → MLP policy → [mu_v, mu_w]
    """

    def __init__(
        self,
        obs_dim: int = 48,
        pop_size: int = 4,
        history_len: int = 4,
        hidden_dim: int = 512,
        num_layers: int = 4,
        max_v: float = 0.6,
        max_w: float = 2.0,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_size = pop_size
        self.history_len = history_len
        self.pop_dim = obs_dim * pop_size  # 192

        # Population encoder (shared across timesteps)
        self.encoder = PopEncoder(obs_dim=obs_dim, pop_size=pop_size)

        # Temporal mixer: aggregate history into single representation
        self.temporal_mixer = nn.Sequential(
            nn.Linear(self.pop_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        # Feedforward policy network (stable under PPO)
        layers: list = []
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            ])
        layers.append(nn.Linear(hidden_dim, 2))  # [mu_v, mu_w]
        self.policy = nn.Sequential(*layers)

        # Action noise (calibrated for [-1, 1] action range)
        self.log_std = nn.Parameter(torch.tensor([-1.0, -1.0], dtype=torch.float32))

        # Action scaling
        self.max_v = float(max_v)
        self.max_w = float(max_w)

    def init_history(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Initialize empty history buffer [B, history_len-1, obs_dim]."""
        return torch.zeros(batch_size, self.history_len - 1, self.obs_dim, device=device)

    def update_history(self, history: torch.Tensor, new_obs: torch.Tensor) -> torch.Tensor:
        """Update history: shift left, append new obs. [B, H-1, D] → [B, H-1, D]."""
        # new_obs: [B, D], history: [B, H-1, D]
        return torch.cat([history[:, 1:], new_obs.unsqueeze(1)], dim=1)

    def forward(
        self,
        obs: torch.Tensor,
        history: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            obs: [B, obs_dim] current observation
            history: [B, history_len-1, obs_dim] previous observations
            
        Returns:
            mu: [B, 2] action means (physical v, w)
            std: [B, 2] action stds
        """
        B = obs.shape[0]
        device = obs.device

        # Build full history: [B, history_len, obs_dim]
        if history is None or history.numel() == 0:
            history = torch.zeros(B, self.history_len - 1, self.obs_dim, device=device)
        full_history = torch.cat([obs.unsqueeze(1), history], dim=1)  # [B, H, D]

        # Population encode each timestep
        pop_in = self.encoder(full_history.view(-1, self.obs_dim))  # [B*H, pop_dim]
        pop_in = pop_in.view(B, self.history_len, self.pop_dim)  # [B, H, pop_dim]

        # Average across timesteps for temporal aggregation
        pop_in = pop_in.mean(dim=1)  # [B, pop_dim]

        # Policy network
        x = self.temporal_mixer(pop_in)  # [B, hidden_dim]
        for layer in self.policy[:-1]:
            x = layer(x)
        mu = self.policy[-1](x)  # [B, 2]

        # Scale to physical action space
        mu_v = (0.5 * (mu[..., 0] + 1.0)) * self.max_v  # [0, max_v]
        mu_w = mu[..., 1] * self.max_w  # [-max_w, max_w]
        mu = torch.stack([mu_v, mu_w], dim=-1)

        std = torch.exp(self.log_std.clamp(-4.0, 1.0))
        return mu, std

    def act(
        self,
        obs: torch.Tensor,
        history: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action with history tracking.
        
        Returns:
            action: [B, 2] physical actions (v, w)
            log_prob: [B] log probability
            mu: [B, 2] action means
            next_history: [B, history_len-1, obs_dim] updated history
        """
        mu, std = self.forward(obs, history)

        if deterministic:
            action = mu
        else:
            dist = Normal(mu, std)
            action = dist.sample().clamp(0, self.max_v)
            action[:, 1] = action[:, 1].clamp(-self.max_w, self.max_w)

        log_prob = Normal(mu, std).log_prob(action).sum(dim=-1)
        next_history = self.update_history(history, obs)

        return action, log_prob, mu, next_history

    def act_norm(
        self,
        obs: torch.Tensor,
        history: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample action in normalized [-1, 1]^2 space with history tracking."""
        mu, std = self.forward(obs, history)

        # Normalize to [-1, 1]
        mu_norm = 2.0 * (mu[..., 0] / self.max_v) - 1.0  # [0, max_v] → [-1, 1]
        w_norm = mu[..., 1] / self.max_w  # [-max_w, max_w] → [-1, 1]
        mu_norm = torch.stack([mu_norm, w_norm], dim=-1).clamp(-1.0, 1.0)

        if deterministic:
            action = mu_norm
        else:
            dist = Normal(mu_norm, std)
            action = dist.sample().clamp(-1.0, 1.0)

        log_prob = Normal(mu_norm, std).log_prob(action).sum(dim=-1)
        next_history = self.update_history(history, obs)

        return action, log_prob, mu_norm, next_history

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return zeroed history buffer (replaces membrane state)."""
        return self.init_history(batch_size, device)

    @staticmethod
    def reset_state_on_done(history: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Zero history for done environments.
        
        Args:
            history: [B, history_len-1, obs_dim]
            done: [B] boolean tensor
        """
        # done: [B] -> keep: [B, 1, 1] for broadcasting with [B, H, D]
        keep = (1.0 - done.unsqueeze(-1).unsqueeze(-1).float())
        return history * keep

    @staticmethod
    def map_to_env_actions(act_norm: torch.Tensor, max_v: float, max_w: float):
        """Map symmetric [-1, 1] actions -> v in [0, max_v], w in [-max_w, max_w]."""
        a = act_norm.clamp(-1.0, 1.0)
        v_cmd = 0.5 * (a[..., 0] + 1.0) * max_v
        w_cmd = a[..., 1] * max_w
        return v_cmd, w_cmd

    @staticmethod
    def normalize_env_actions(v_cmd: torch.Tensor, w_cmd: torch.Tensor, max_v: float, max_w: float) -> torch.Tensor:
        """Map physical (v_cmd, w_cmd) -> symmetric [-1, 1]^2."""
        u_v = (2.0 * (v_cmd / max_v) - 1.0).clamp(-1.0, 1.0)
        u_w = (w_cmd / max_w).clamp(-1.0, 1.0)
        return torch.stack([u_v, u_w], dim=-1)

    def evaluate_norm(self, obs: torch.Tensor, history: torch.Tensor, actions_norm: torch.Tensor):
        """Evaluate log_prob and entropy for TA-SNN (matches SymmetricPopSANActor interface).
        
        Args:
            obs: [B, obs_dim] current observation
            history: [B, history_len-1, obs_dim] previous observations
            actions_norm: [B, 2] normalized actions
            
        Returns:
            log_prob: [B] log probability
            entropy: [B] entropy
            next_history: [B, history_len-1, obs_dim] updated history
        """
        mu, std = self.forward(obs, history)
        
        # Normalize to [-1, 1]
        mu_norm = 2.0 * (mu[..., 0] / self.max_v) - 1.0
        w_norm = mu[..., 1] / self.max_w
        mu_norm = torch.stack([mu_norm, w_norm], dim=-1).clamp(-1.0, 1.0)
        
        dist = torch.distributions.Normal(mu_norm, std)
        log_prob = dist.log_prob(actions_norm.float()).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        next_history = self.update_history(history, obs)
        return log_prob, entropy, next_history
