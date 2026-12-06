"""Tests for GPU-vectorized warehouse environment and Caspian EONS SNN."""

import torch

from sim.gpu_env import GPUWarehouseEnv, build_default_scenarios
from sim.snn_eons import CaspianEONSPopulation, EONSConfig, run_greedy_baselines


def test_gpu_env_and_caspian_eons_smoke():
    assert torch.cuda.is_available()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    scenarios = build_default_scenarios()
    cfg = EONSConfig(population_size=8, num_scenarios=len(scenarios), num_robots=6)
    env = GPUWarehouseEnv(
        batch_size=cfg.population_size * cfg.num_scenarios,
        scenarios=scenarios,
        num_robots=cfg.num_robots,
        max_time=10.0,
        us_max_range=0.45,
    )
    pop = CaspianEONSPopulation(cfg, seed=42)

    obs = env.reset()
    assert obs.shape == (32, 6, 16)
    assert obs.device.type == "cuda"
    # Ultrasonic rays normalized to [0, 1] with us_max_range = 0.45
    assert obs[..., :5].min().item() >= 0.0
    assert obs[..., :5].max().item() <= 1.0 + 1e-5

    for _ in range(20):
        cmd_v, cmd_w = pop.act(obs, env.max_v, env.max_w)
        assert cmd_v.shape == (32, 6)
        assert cmd_w.shape == (32, 6)
        obs = env.step(cmd_v, cmd_w)

    g_mk = torch.full((4,), 60.0, device="cuda")
    g_fl = torch.full((4,), 25.0, device="cuda")
    g_ds = torch.full((4,), 30.0, device="cuda")
    fit, bd = env.compute_fitness(g_mk, g_fl, g_ds, pop.get_network_complexity())
    assert fit.shape == (8,)
    assert torch.isfinite(fit).all()

    pop.evolve(fit)
    assert pop.node_mask.shape == (8, 48)


def test_greedy_baseline_runner():
    scenarios = build_default_scenarios()
    res, mk, fl, ds = run_greedy_baselines(scenarios, max_time=150.0, us_max_range=0.45)
    assert len(res) == 4
    assert all(r["delivered"] > 0 and r["total_items"] >= 10 for r in res)
    assert mk.shape == (4,) and (mk > 0).all()


def test_training_improvements_suite():
    import math
    from sim.gpu_env import build_curriculum_scenarios, compute_scaled_max_time

    # 1. Widened +-90 deg ultrasonic FOV
    sc1, r1, w1 = build_curriculum_scenarios(1)
    assert r1 == 2 and w1 > 0.23
    sc2, r2, w2 = build_curriculum_scenarios(2)
    assert r2 == 6 and w2 > 0.23
    sc3, r3, w3 = build_curriculum_scenarios(3)
    assert r3 == 6 and w3 == 0.23

    # 2. Scaled MAX_TIME
    t_small = compute_scaled_max_time(sc1, num_robots=2)
    t_large = compute_scaled_max_time(sc3, num_robots=6)
    assert t_large > 200.0 and t_small >= 120.0

    # 3. Curriculum transition + NSGA-II + Hybrid ES + act/act_single parity
    cfg = EONSConfig(population_size=20, num_scenarios=len(sc1), num_robots=r1)
    pop = CaspianEONSPopulation(cfg, seed=11)
    env1 = GPUWarehouseEnv(batch_size=20 * len(sc1), scenarios=sc1, num_robots=r1, max_time=10.0)
    angles_deg = env1.us_angles_rel.cpu().numpy() * 180.0 / math.pi
    assert abs(angles_deg[0] + 90.0) < 1e-3 and abs(angles_deg[-1] - 90.0) < 1e-3

    obs1 = env1.reset()
    pop.reset_state()
    cv_all, cw_all = pop.act(obs1, env1.max_v, env1.max_w)
    pop.reset_state()
    cv_0, cw_0 = pop.act_single(0, obs1.view(20, len(sc1) * r1, 16)[0], env1.max_v, env1.max_w)
    assert torch.allclose(cv_all[: len(sc1)].reshape(-1), cv_0, atol=1e-4)
    assert torch.allclose(cw_all[: len(sc1)].reshape(-1), cw_0, atol=1e-4)

    g_mk = torch.full((len(sc1),), 60.0, device="cuda")
    g_fl = torch.full((len(sc1),), 25.0, device="cuda")
    g_ds = torch.full((len(sc1),), 30.0, device="cuda")
    fit, bd = env1.compute_fitness(g_mk, g_fl, g_ds, pop.get_network_complexity(), safety_weight=w1)
    assert "throughput" in bd
    objectives = torch.stack([bd["r_progress"], bd["r_speed"], -bd["p_safety"]], dim=-1)
    pop.evolve(fit, objectives=objectives)

    # ES polish preserves topology of top_k elites
    top0 = int(torch.argmax(fit).item())
    nmask_before = pop.node_mask[top0].clone()
    emask_before = pop.edge_mask[top0].clone()
    pop.evolve_es_polish(fit, top_k=16, sigma_w=4.0, sigma_th=2.0)
    assert torch.equal(pop.node_mask[0], nmask_before)
    assert torch.equal(pop.edge_mask[0], emask_before)

    # Transition to Stage 2 (6 robots)
    pop.set_num_robots(r2, num_scenarios=len(sc2))
    env2 = GPUWarehouseEnv(batch_size=20 * len(sc2), scenarios=sc2, num_robots=r2, max_time=10.0)
    obs2 = env2.reset()
    cv2, cw2 = pop.act(obs2, env2.max_v, env2.max_w)
    assert cv2.shape == (20 * len(sc2), r2) and cw2.shape == (20 * len(sc2), r2)

