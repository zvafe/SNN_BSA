# ANTIGRAVITY_RULES: Primary Tobacco Factory CT-SGNN AMR Swarm

## 1. Rule Precedence & Scope
1. **`BLUEPRINT.md` Section 0 invariants override everything.** Never violate them for convenience, speed, or brevity.
2. **Ponytail / YAGNI Subordination:** Apply minimal-code discipline strictly to *boilerplate and abstractions* (keep ROS 2 nodes, scripts, and configs lean and reuse existing stack code). **Never** cut SNN dynamics, Semi-MDP math, ablation baselines, safety watchdogs, or verification tests.
3. **No `shortcut:` comments in critical paths:** Never defer safety logic (`khepera4_thin_client`), atomic inventory locking, MAPF reservation checks, SNN membrane state handling, or PPO gradient/mask math.
4. **Phase Gating:** Work on one phase from `BLUEPRINT.md` Section 5 at a time. Do not scaffold or edit files for Phase $N+1$ until Phase $N$'s Definition of Done (DoD) passes.

---

## 2. ROS 2 Jazzy & Gazebo Harmonic Rules
* **API Lock:** Target **ROS 2 Jazzy** and **Gazebo Harmonic (`gz-sim`)** exclusively.
  * **Forbidden:** `gazebo_ros` Classic 11 plugins (`libgazebo_ros_diff_drive.so`, `libgazebo_ros_ray_sensor.so`), `/gazebo/set_entity_state`, and spawning per-robot `nav2_bringup` stacks.
  * **Required:** `gz-sim` native plugins (`gz-sim-diff-drive-system`, `gz-sim-sensors-system`), `ros_gz_bridge`, and RViz2 `visualization_msgs/msg/MarkerArray` for cargo visualization.
* **Namespacing & TF:** Every robot topic and TF frame must be prefixed with `robot_{i}/` (`robot_0/base_link`, `robot_0/odom`, `robot_0/scan`). Only `/map` is global. Never hardcode `/cmd_vel` or `/scan` without namespace resolution.
* **Tier 1 Safety (`khepera4_thin_client`, C++):**
  * Zero heap allocations inside the control loop.
  * Enforce a strict `200 ms` `cmd_vel` dead-man watchdog (publish zero twist on timeout).
  * Onboard virtual bumper must clamp or zero forward velocity immediately on IR/LiDAR threshold breach, independent of server latency.
* **Tier 2 Traffic (`factory_traffic_manager`):**
  * Single-lane storage spurs ($\ge 0.65\text{ m}$) must use mutually exclusive lease locks (max 1 robot).
  * Always support mid-corridor fault injection (stalled robot becomes a static obstacle, triggering atomic lock rollback and MAPF reroute).
* **Map Pipeline:** Generate `.pgm`, `.yaml`, and topological roadmap JSONs deterministically via `sdf_to_map.py`. Never rely on manual SLAM bags.

---

## 3. PyTorch, `snnTorch`, PyG & ONNX Rules
* **Stateful Continuous-Time LIF:**
  * Persist membrane tensors $U^{(l)}$ across scheduling events within an episode; decay by $\exp(-\Delta t_k / \tau^{(l)})$ using real physical $\Delta t_k$.
  * Call membrane reset **only** on `env.reset()`.
  * Detach membrane tensors at Truncated BPTT chunk boundaries (`mem.detach()` every 32 events) to prevent OOM and exploding gradients.
  * Use `reset_mechanism="subtract"` and `snntorch.surrogate.atan(alpha=2.0)`.
* **Graph Schema & Masking:**
  * Never add ordinal `item_type_id_norm` scalars or unused `battery_soc` features.
  * Normalize all distances by layout diameter $D_{\text{map}}$ so weights transfer zero-shot from `Layout A` to `Layout B`.
  * Both training and evaluation must use the **Autoregressive Masked Pointer Decoder** with `-inf` (or `-1e9` for FP16/ONNX safety) action masking before softmax. Never substitute Hungarian matching at inference.
  * Keep the Value Critic **non-spiking and decoupled** from the Actor's spiking backbone.
* **RL Math & Sparsity:**
  * Never put spike-count penalties in the environment reward `R_k`.
  * Enforce target firing rate $\rho^* = 0.15$ only via the differentiable auxiliary loss $\lambda_{\text{homeo}}(\bar{S} - \rho^*)^2$ in the PPO optimizer step.
  * Compute GAE advantages with time-aware discounting $\gamma_k = \exp(-\alpha \Delta t_k)$.
* **ONNX Runtime (CPU) Compatibility:**
  * The Actor's `forward()` must accept and return explicit membrane state tensors (`mem_in -> mem_out`) with no Python-side mutable hidden state attributes during export.
  * Verify `torch.onnx.export` + `onnxruntime` numerical parity (`atol=1e-4`) and `< 1 ms` CPU latency before closing Phase 5.

---

## 4. Coding, Testing & Reporting Discipline
* **Read Before Writing:** Inspect existing files, launch scripts, and URDF/SDF trees before creating new modules. Reuse existing helpers rather than duplicating logic.
* **Mandatory Micro-Tests:** Any PR/edit touching state machines, reservation locks, graph builders, action masks, or SNN dynamics must include a focused `pytest` or `gtest` verifying edge cases (e.g., `capacity=3` multi-box tour, zero-stock mask, non-zero surrogate gradient, watchdog timeout).
* **Reproducibility:** Pin random seeds across `random`, `numpy`, and `torch`. Benchmark scripts must output raw per-seed CSVs for all 30 seeds alongside Mean $\pm$ 95% CI and Wilcoxon p-values.
* **End-of-Turn Verification Summary:** End every coding turn with a 3-line block:
  1. **Changed:** Exact files modified/created.
  2. **Verified:** Commands/tests actually run and their pass/fail status.
  3. **Unchecked / Risks:** Anything not executed (e.g., Gazebo GUI not launched) or edge cases left open.