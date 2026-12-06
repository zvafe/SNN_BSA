"""Unit tests and GPU throughput benchmark for GPUWarehouseEnvOptionB."""

import math
import time

import torch

from sim.gpu_env import (
    ITEM_COMPLETED,
    ITEM_INACTIVE,
    ITEM_PENDING,
    ITEM_PICKED_UP,
    ScenarioSpec,
    build_default_scenarios,
)
from sim.gpu_env_option_b import DWELL_LOADING, DWELL_NONE, DWELL_UNLOADING, GPUWarehouseEnvOptionB


def _make_simple_scenarios(n: int = 1) -> list[ScenarioSpec]:
    return [ScenarioSpec(name=f"test_{i}", seed=42 + i, num_batches=2, min_items=2, max_items=4) for i in range(n)]


def test_shapes_and_tensor_layouts():
    assert torch.cuda.is_available()
    scenarios = build_default_scenarios()
    B, R = 16, 6
    env = GPUWarehouseEnvOptionB(batch_size=B, scenarios=scenarios, num_robots=R, max_time=60.0)

    local_obs, global_state = env.reset()
    assert local_obs.shape == (B, R, 48)
    assert global_state.shape == (B, 64)
    assert local_obs.device.type == "cuda"
    assert global_state.device.type == "cuda"
    assert torch.isfinite(local_obs).all()
    assert torch.isfinite(global_state).all()
    assert torch.all(global_state[:, 56:64] == 0.0)
    assert local_obs[..., :5].min().item() >= 0.0
    assert local_obs[..., :5].max().item() <= 1.0 + 1e-5

    cmd_v = torch.full((B, R), 0.3, device="cuda")
    cmd_w = torch.zeros((B, R), device="cuda")
    obs2, state2, rewards, dones, info = env.step(cmd_v, cmd_w)
    assert obs2.shape == (B, R, 48)
    assert state2.shape == (B, 64)
    assert rewards.shape == (B, R)
    assert dones.shape == (B,)
    assert isinstance(info, dict)
    assert torch.isfinite(rewards).all()

    # Partial robot count (R=2) zero-pads remaining 4 slots in global_state[0:36]
    env2 = GPUWarehouseEnvOptionB(batch_size=4, scenarios=_make_simple_scenarios(1), num_robots=2)
    _, st2 = env2.reset()
    assert st2.shape == (4, 64)
    assert torch.all(st2[:, 12:36] == 0.0)


def test_zero_bidder_auto_pickup_and_dropoff():
    scenarios = [ScenarioSpec(name="pickup_test", seed=7, num_batches=1, min_items=2, max_items=2)]
    env = GPUWarehouseEnvOptionB(batch_size=2, scenarios=scenarios, num_robots=3, max_time=60.0)
    env.reset()

    # Clear queue and place 1 high-priority item at bay 0 -> station 1, and 1 low-priority at bay 0 -> station 0
    env.item_valid.zero_()
    env.item_status.fill_(ITEM_INACTIVE)

    bay_idx = 0
    bay_xy = env.bay_pos[bay_idx]
    st1_xy = env.station_pos[1]
    st0_xy = env.station_pos[0]

    env.item_valid[:, :2] = True
    env.item_status[:, :2] = ITEM_PENDING
    env.item_bay_idx[:, :2] = bay_idx
    env.item_bay_pos[:, :2] = bay_xy
    env.item_st_idx[:, 0] = 0
    env.item_st_pos[:, 0] = st0_xy
    env.item_priority[:, 0] = 3.0
    env.item_st_idx[:, 1] = 1
    env.item_st_pos[:, 1] = st1_xy
    env.item_priority[:, 1] = 11.0
    env._update_bay_stats()

    # Place robot 0 within 0.18m of bay 0, robot 1 & 2 far away
    env.pos[:, 0] = bay_xy + torch.tensor([0.10, 0.0], device="cuda")
    env.pos[:, 1] = torch.tensor([4.0, 3.0], device="cuda")
    env.pos[:, 2] = torch.tensor([4.5, 3.0], device="cuda")

    zero_v = torch.zeros((2, 3), device="cuda")
    zero_w = torch.zeros((2, 3), device="cuda")

    # Step 1: Robot 0 auto-claims highest-priority item (idx 1, station 1)
    _, _, rewards, _, _ = env.step(zero_v, zero_w)
    assert torch.all(env.carrying_item_idx[:, 0] == 1)
    assert torch.all(env.carrying_station_id[:, 0] == 1)
    assert torch.all(env.item_status[:, 1] == ITEM_PICKED_UP)
    assert torch.all(env.robot_dwelling_type[:, 0] == DWELL_LOADING)
    # Pickup bonus (+1.5) minus living (-0.005)
    assert torch.all(rewards[:, 0] > 1.4)

    # Complete remaining 7 steps of 0.40s loading dwell (total 8 * 0.05 = 0.40s)
    for _ in range(7):
        env.step(zero_v, zero_w)
    assert torch.all(env.robot_dwelling_type[:, 0] == DWELL_NONE)
    assert torch.all(env.carrying_station_id[:, 0] == 1)

    # Move robot 0 to WRONG station (station 0): must NOT unload
    env.pos[:, 0] = st0_xy
    env.step(zero_v, zero_w)
    assert torch.all(env.robot_dwelling_type[:, 0] == DWELL_NONE)
    assert torch.all(env.carrying_station_id[:, 0] == 1)

    # Move robot 0 to MATCHING station (station 1): starts 0.40s unloading dwell
    env.pos[:, 0] = st1_xy + torch.tensor([0.05, 0.0], device="cuda")
    env.step(zero_v, zero_w)
    assert torch.all(env.robot_dwelling_type[:, 0] == DWELL_UNLOADING)

    # Run remaining 7 steps to finish unloading dwell
    for i in range(7):
        _, _, r_step, _, _ = env.step(zero_v, zero_w)
        if i == 6:
            # Delivery bonus (3.0 + 0.3 * 11.0 = 6.3) + team throughput (+1.0)
            assert torch.all(r_step[:, 0] > 7.0)
            # Team throughput (+1.0) broadcast to idle teammates too
            assert torch.all(r_step[:, 1] > 0.9)

    assert torch.all(env.item_status[:, 1] == ITEM_COMPLETED)
    assert torch.all(env.carrying_station_id[:, 0] == -1)
    assert torch.all(env.carrying_item_idx[:, 0] == -1)
    assert torch.all(env.robot_dwelling_type[:, 0] == DWELL_NONE)
    assert torch.all(env.item_deliv_t[:, 1] < env.max_time)


def test_wide_raycaster_detects_walls_obstacles_and_robots():
    scenarios = _make_simple_scenarios(1)
    env = GPUWarehouseEnvOptionB(batch_size=1, scenarios=scenarios, num_robots=2, us_max_range=0.45)
    env.reset()

    angles_deg = env.us_angles_rel.cpu().numpy() * 180.0 / math.pi
    assert abs(angles_deg[0] + 90.0) < 1e-3
    assert abs(angles_deg[2]) < 1e-3
    assert abs(angles_deg[-1] - 90.0) < 1e-3

    # 1. Wall detection on right (+90/-90): robot near bottom wall y=0.15, facing East (theta=0)
    # Ray 0 is -90 deg (pointing South toward y=0 wall, dist ~0.15m < 0.45m)
    env.pos[0, 0] = torch.tensor([4.0, 0.15], device="cuda")
    env.theta[0, 0] = 0.0
    env.pos[0, 1] = torch.tensor([6.0, 5.0], device="cuda")
    env._sense_and_observe()
    assert env.obs_buf[0, 0, 0].item() > 0.5  # -90 deg ray sees bottom wall

    # 2. Inter-robot detection on front (0 deg) ray: place robot 1 0.25m ahead of robot 0
    env.pos[0, 0] = torch.tensor([4.0, 3.0], device="cuda")
    env.theta[0, 0] = 0.0
    env.pos[0, 1] = torch.tensor([4.25, 3.0], device="cuda")
    env._sense_and_observe()
    assert env.obs_buf[0, 0, 2].item() > 0.4  # front ray sees robot 1

    # 3. Static obstacle detection: place robot 0 near first obstacle AABB
    if env.O > 0:
        obs0 = env.world_map.obstacles[0]
        cx, cy = obs0.center
        # Place robot 0.20m to the left of obs0.min_x, facing East (theta=0)
        env.pos[0, 0] = torch.tensor([obs0.min_x - 0.20, cy], device="cuda")
        env.theta[0, 0] = 0.0
        env.pos[0, 1] = torch.tensor([0.5, 0.5], device="cuda")
        env._sense_and_observe()
        assert env.obs_buf[0, 0, 2].item() > 0.5


def test_dynamic_injection_shuffle_and_hot_methods():
    scenarios = [
        ScenarioSpec(
            name="dyn",
            seed=99,
            num_batches=1,
            min_items=2,
            max_items=2,
            inject_time=0.20,
            inject_items=[("virginia", "primary_line_1")],
            shuffle_time=0.15,
        )
    ]
    env = GPUWarehouseEnvOptionB(batch_size=2, scenarios=scenarios, num_robots=2)
    env.reset()

    # Initially 2 pending, 1 inactive (injected at t=0.20)
    assert ((env.item_status[0] == ITEM_PENDING) & env.item_valid[0]).sum().item() == 2
    assert ((env.item_status[0] == ITEM_INACTIVE) & env.item_valid[0]).sum().item() == 1
    orig_prio = env.item_priority[0, 0].item()

    zero_v = torch.zeros((2, 2), device="cuda")
    zero_w = torch.zeros((2, 2), device="cuda")
    # Advance 4 steps -> sim_time = 0.20s (triggers shuffle at 0.15s and inject at 0.20s)
    for _ in range(4):
        env.step(zero_v, zero_w)

    assert torch.all(env.shuffled_done)
    assert abs(env.item_priority[0, 0].item() - (15.0 - orig_prio)) < 1e-4
    assert (env.item_status[0] == ITEM_PENDING).sum().item() == 3

    # Hot-deploy via inject_batch
    n_inj = env.inject_batch([("burley", "primary_line_2"), ("casing", "primary_line_1")], priority=13.5)
    assert n_inj == 2
    assert (env.item_status[0] == ITEM_PENDING).sum().item() == 5
    assert env.item_priority[0, 3].item() == 13.5

    # Hot-reorder via reorder_pending
    env.reorder_pending(new_priorities=7.0)
    pending_mask = (env.item_status == ITEM_PENDING) & env.item_valid
    assert torch.all(env.item_priority[pending_mask] == 7.0)


def test_reward_shaping_penalties():
    scenarios = _make_simple_scenarios(1)
    env = GPUWarehouseEnvOptionB(batch_size=1, scenarios=scenarios, num_robots=2)
    env.reset()

    # Force robot 0 into wall collision (new edge = -1.5, ongoing = -0.3)
    env.pos[0, 0] = torch.tensor([0.075, 3.0], device="cuda")
    env.theta[0, 0] = math.pi  # facing West wall
    env.pos[0, 1] = torch.tensor([4.0, 3.0], device="cuda")
    pot_d, pot_v = env._compute_target_potential()
    env.prev_potential_dist.copy_(pot_d)
    env.prev_potential_valid.copy_(pot_v)
    env.v[0, 0] = 0.5

    cmd_v = torch.tensor([[0.5, 0.0]], device="cuda")
    cmd_w = torch.tensor([[0.0, 0.0]], device="cuda")
    _, _, r1, _, _ = env.step(cmd_v, cmd_w)
    assert r1[0, 0].item() < -1.4  # -1.5 collision edge

    env.v[0, 0] = 0.5
    _, _, r2, _, _ = env.step(cmd_v, cmd_w)
    assert -0.45 < r2[0, 0].item() < -0.25  # -0.3 ongoing collision

    # Spin-without-progress penalty (-0.02)
    env.pos[0, 0] = torch.tensor([2.0, 3.0], device="cuda")
    env.in_collision.zero_()
    env.v.zero_()
    env.w[0, 0] = 2.0
    _, _, r3, _, _ = env.step(torch.zeros((1, 2), device="cuda"), torch.tensor([[2.0, 0.0]], device="cuda"))
    assert r3[0, 0].item() <= -0.02


def test_gpu_throughput_benchmark():
    assert torch.cuda.is_available()
    scenarios = build_default_scenarios()
    B, R = 256, 6
    env = GPUWarehouseEnvOptionB(batch_size=B, scenarios=scenarios, num_robots=R, max_time=120.0)
    env.reset()

    cmd_v = torch.full((B, R), 0.35, device="cuda")
    cmd_w = torch.full((B, R), 0.25, device="cuda")

    # Warmup (includes torch.compile if active)
    for _ in range(10):
        env.step(cmd_v, cmd_w)
    torch.cuda.synchronize()

    n_steps = 200
    t0 = time.perf_counter()
    for _ in range(n_steps):
        obs, state, rew, done, _ = env.step(cmd_v, cmd_w)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    ms_per_step = (elapsed / n_steps) * 1000.0
    agent_steps_per_sec = (B * R * n_steps) / elapsed
    print(f"\n[Benchmark B={B}, R={R}] {ms_per_step:.3f} ms/step | {agent_steps_per_sec:,.0f} agent-steps/s")

    assert torch.isfinite(obs).all()
    assert torch.isfinite(state).all()
    assert torch.isfinite(rew).all()
    assert ms_per_step < 20.0
    metrics = env.get_metrics()
    assert metrics["delivered"].shape == (B,)
