# MASTER ENGINEERING BLUEPRINT: Continuous-Time Spiking GNN Orchestrator for Primary Tobacco Factory AMR Swarms

**Document Role:** Canonical Technical Reference & Agent Execution Spec (`BLUEPRINT.md`)  
**Target Agent:** Antigravity Desktop (Gemini 3.8)  
**Research Mandate:** Spiking Graph Neural Networks (SGNNs) are a **hard, non-negotiable research requirement**. Do not substitute the primary policy with a non-spiking network; non-spiking GNNs are strictly for ablation baselines.

---

## 0. Agent Directives & Non-Negotiable Invariants

When generating code, configs, or tests for this repository, **always enforce these invariants**:

1. **Pinned Stack Only:** `ROS 2 Jazzy` + `Gazebo Harmonic (gz-sim)` + `PyTorch 2.x` + `snnTorch` + `PyTorch Geometric` + `Google OR-Tools (CP-SAT)` + `ONNX Runtime (CPU)`. Never generate legacy Gazebo Classic 11 plugins or `set_entity_state` service calls.
2. **Stateful Continuous-Time SNNs:** Never reset LIF membrane potentials between factory scheduling events within an episode. Membrane states persist across events and decay by real elapsed physical time $\Delta t_k$. Reset membrane states **only** on episode termination (`env.reset()`).
3. **No Spike Penalty in RL Reward:** Never put `-c * N_spikes` inside the scalar RL environment reward. Firing-rate sparsity is enforced exclusively via a differentiable auxiliary homeostasis loss in the PPO optimizer step.
4. **No Train–Test Policy Mismatch:** Never train with independent categorical sampling and evaluate with 1-to-1 Hungarian matching. Both training and inference use the exact same **Autoregressive Masked Pointer Decoder**.
5. **No Per-Robot Full Nav2 Stacks:** Do not spawn $N$ isolated Nav2 stacks for multi-robot coordination. Use the centralized **MAPF Traffic Manager + Edge/Bay Lease Locks** paired with lightweight per-robot path tracking and ORCA/RVO2 local smoothing.
6. **No Online RL Inside Gazebo:** Never run tens of thousands of PPO training steps inside 3D Gazebo. Use **System Identification (SysID)** from scripted Gazebo runs to calibrate the Stage A 2D Graph Twin with empirical domain randomization.
7. **Zero Dead State Variables:** Battery SoC and charging stations are **out of scope for v1**. Do not include `battery_soc` in node features or `charge_station` logic in the environment unless explicitly enabled in a future Phase 6.
8. **Domain Purity:** The factory models **Leaf & Casing Warehouse $\rightarrow$ Primary Processing Intake Lines** (Virginia, Burley, Oriental, Casing). Do not mix NTM (Non-Tobacco Materials: paper, filters, foil) into Primary Processing.

---

## 1. Hardware Targets & Repository Layout

### Compute Targets
| Role | Hardware | Execution Scope |
| :--- | :--- | :--- |
| **Workstation (Dev/Train)** | Ryzen 5 7600X \| RTX 5060 Ti \| 32 GB DDR5 (Ubuntu 24.04) | Stage A vectorized RL training, Gazebo Harmonic SysID & validation, benchmark suite. |
| **Portable Demo Target** | Ryzen 7 7000 \| RTX 4060 (8 GB) \| 16 GB DDR5 | Gazebo/RViz2 live demo + **ONNX Runtime (CPU)** SGNN inference (`< 1 ms`, `0 MB` VRAM). |
| **Physical Robot Target** | Khepera IV (800 MHz ARM Cortex-A8, 256–512 MB RAM) | Thin client: wheel PID, encoder/IMU odometry, onboard C/C++ virtual bumper + `200 ms` `cmd_vel` watchdog. |

### Canonical Workspace Structure (`~/factory_ws`)
```text
factory_ws/
├── BLUEPRINT.md                          # This specification
├── src/
│   ├── khepera4_description/             # Extracted & ported Jazzy/Harmonic URDF/SDF from spal-test
│   ├── khepera4_thin_client/             # Tier 1: C++ safety bumper + 200ms cmd_vel dead-man watchdog
│   ├── factory_worlds/                   # Layout A & B SDFs + programmatic sdf_to_map.py (PGM/YAML/Roadmap)
│   ├── factory_traffic_manager/          # Tier 2: Centralized MAPF (PIBT/PBS) + edge locks + Pure Pursuit/ORCA
│   ├── factory_mes_sim/                  # Order generator, intake buffer depletion, cargo manifest FSM, RViz markers
│   ├── factory_orchestrator/             # Tier 3: ROS 2 event-driven dispatcher (CT-SGNN ONNX + Baselines)
│   └── factory_rl_twin/                  # Standalone Python package: 2D Graph Twin, CT-SGNN, Semi-MDP PPO, SysID
└── benchmarks/                           # Fixed evaluation harness, 30-seed runner, Pareto CSV/plot generators
```

---

## 2. Three-Tier Cyber-Physical Architecture

```text
+---------------------------------------------------------------------------------+
| TIER 3: Continuous-Time Event-Driven SGNN Orchestrator (Central Server)         |
| - Triggered asynchronously on: NEW_ORDER, ROBOT_IDLE, TASK_COMPLETE, FAULT      |
| - Input: Live Congestion-Weighted HeteroData Graph + Persistent LIF Membranes   |
| - Output: Autoregressive Validated Task Assignments (Pickup / Deliver / Hold)   |
+---------------------------------------+-----------------------------------------+
                                        | ROS 2 Action (/fleet/dispatch_manifest)
                                        v
+---------------------------------------------------------------------------------+
| TIER 2: Centralized MAPF Traffic Manager (Central Server)                       |
| - Directed topological lane graph + mutually exclusive spur/bay reservation locks|
| - Priority-Based Search (PBS) / PIBT conflict-free reservation table            |
| - Per-robot lightweight Regulated Pure Pursuit + ORCA/RVO2 local velocity filter|
+---------------------------------------+-----------------------------------------+
                                        | Wi-Fi Intranet (ROS 2 DDS)
                                        v
+---------------------------------------------------------------------------------+
| TIER 1: Khepera IV Thin Client / Gazebo Harmonic Abstraction                    |
| - Closed-loop wheel PID + odometry/localization                                 |
| - Onboard C/C++ Virtual Bumper (IR/LiDAR stop) + 200 ms cmd_vel watchdog        |
| - Docking FSM: pos_err <= 0.05 m, yaw_err <= 0.15 rad, v < 0.02 m/s             |
+---------------------------------------------------------------------------------+
```

### Physical & Simulation Geometry Specs
* **Robot Footprint:** Khepera IV diameter $0.14\text{ m}$ (`robot_radius: 0.075 m`).
* **Factory Floor (`Layout A` & `Layout B`):** $8.0\text{ m} \times 6.0\text{ m}$ enclosed floor.
  * **Two-Way Main Corridors:** $0.90\text{ m}$ wide (two directed lanes, $0.45\text{ m}$ each).
  * **Single-Lane Storage Bay Spurs:** $\ge 0.65\text{ m}$ wide (mutually exclusive reservation lock: max 1 robot per spur).
  * **Costmap / Clearance Margin (where used):** `inflation_radius: 0.11 m`, `cost_scaling_factor: 10.0`.
* **Semantic Zones (`Layout A`):**
  * *Leaf & Casing Racks (North):* `bay_virginia_a1`, `bay_virginia_a2`, `bay_burley_b1`, `bay_oriental_c1`, `bay_casing_d1`.
  * *Primary Processing Intakes (South):* `primary_line_1`, `primary_line_2` (each maintains a continuous per-ingredient intake buffer that drains at a defined production rate; buffer reaching `0` accrues starvation time).
* **Map Generation:** Run `factory_worlds/scripts/sdf_to_map.py` to programmatically rasterize SDF wall geometry into `.pgm`/`.yaml` occupancy grids and topological roadmap JSONs. **Do not manually teleoperate SLAM.**
* **Cargo Abstraction & Multi-Box Manifest:**
  * Each robot carries a structured manifest: `cargo: dict[str, int]` with `sum(cargo.values()) <= max_capacity`.
  * **Atomic Inventory Locking:** On task dispatch, reserve target bay stock and decrement pending BOM demand immediately; roll back atomically if the robot faults.
  * **Dwell Times:** Pickup $\Delta t_{\text{load}} = 2.0\text{ s}$ per unit; Drop-off $\Delta t_{\text{unload}} = 1.5\text{ s}$ per unit.
  * **Visuals:** Publish color-coded carried payload markers via RViz2 `visualization_msgs/MarkerArray` (zero Gazebo physics entity mutation).

---

## 3. Continuous-Time Spiking GNN (CT-SGNN) Specification

### 3.1 Heterogeneous Graph Schema (`torch_geometric.data.HeteroData`)
All scalar features are normalized to $[0, 1]$ (or standardized relative to floor diameter $D_{\text{map}}$ for layout scale invariance).

* **Node Type `robot` ($N$ nodes, `dim_in = 7`):**
  `[current_load_ratio, max_capacity_norm, max_speed_norm, is_idle, is_faulted, dist_to_nearest_intake_norm, has_cargo_flag]`
* **Node Type `task` ($M$ active bay/order tasks, `dim_in = 6`):**
  `[remaining_qty_norm, urgency_ratio, bay_queue_norm, dist_bay_to_intake_norm, is_bottleneck_flag, reserved_ratio]`
  *(No ordinal `item_type_id_norm` scalar.)*
* **Node Type `intake` ($K$ Primary lines, `dim_in = 4`):**
  `[buffer_fill_ratio, drain_rate_norm, time_to_starvation_norm, active_batch_progress]`
* **Edge Types & Attributes:**
  * `('robot', 'can_pick', 'task')`: `[expected_travel_time_norm, can_carry_binary, load_fit_ratio]`
  * `('robot', 'can_deliver', 'intake')`: `[expected_travel_time_norm, matching_cargo_qty_norm, intake_starving_flag]`
  * `('task', 'feeds', 'intake')`: `[expected_travel_time_norm, bom_fraction_norm]`
  * `('robot', 'peer', 'robot')`: `[topological_dist_norm]` (for bounded lateral inhibition among nearby robots)
* **Dynamic Edge Travel Time:**
  $$\hat{t}_{uv} = \frac{d_{\text{roadmap}}(u, v)}{v_{\max, r}} + \tau_{\text{queue}}(u, v)$$
  Mid-transit robots are projected onto their active roadmap edge rather than snapped to distant waypoints.

### 3.2 Stateful Continuous-Time LIF Dynamics
Between consecutive factory events $k-1$ and $k$ separated by physical time $\Delta t_k = t_k - t_{k-1} \ge 0$:

1. **Inter-Event Continuous Decay (Persistent Memory):**
   $$U^{(l)}_v(t_k^-) = \exp\left(-\frac{\Delta t_k}{\tau^{(l)}_v}\right) U^{(l)}_v(t_{k-1}^+), \quad \tau^{(l)}_v = \text{softplus}(\theta^{(l)}_\tau) + 0.5$$
   *(Allowing neurons to natively track real physical elapsed time, order urgency buildup, and corridor congestion decay.)*
2. **Intra-Event Spiking Message Passing ($T_{\text{sub}} = 8$ internal steps per event):**
   At each internal step $s \in \{1, \dots, T_{\text{sub}}\}$:
   $$U^{(l)}[s] = \beta^{(l)} U^{(l)}[s-1] + I^{(l)}_{\text{graph}}[s] - S^{(l)}[s-1] V_{\text{th}}, \quad S^{(l)}[s] = \Theta\left(U^{(l)}[s] - V_{\text{th}}\right)$$
   * **Reset Mechanism:** Reset-by-subtraction (`reset_mechanism="subtract"` in `snnTorch`).
   * **Surrogate Gradient:** `snntorch.surrogate.atan(alpha=2.0)` (ablate against `fast_sigmoid(slope=25)` in Phase 5).
   * **Bounded Lateral Inhibition:** On `('robot', 'peer', 'robot')` edges, apply LayerNorm + scaled inhibitory weights clipped to $[-0.3, 0]$ to prevent global spike death.
   * **Post-Event State Carryover:** Store $U^{(l)}_v(t_k^+) = U^{(l)}[T_{\text{sub}}]$ for event $k+1$ (detach graph between PPO rollout chunks for Truncated BPTT).

### 3.3 Network Topology (~200k–300k Parameters)
1. **Type-Specific Spiking Encoders:** Linear + LayerNorm + Persistent LIF (`dim_in -> 96`) for `robot`, `task`, and `intake`.
2. **2-Layer Spiking Heterogeneous GraphConv:** Edge-conditioned message passing (`96 -> 96`) with residual membrane connections and bounded robot-peer lateral inhibition.
3. **Autoregressive Masked Pointer Decoder (Actor):**
   * At event $k$, iterate over the ordered queue of available `IDLE` robots $r_1, \dots, r_p$.
   * For each robot $r_i$, compute compatibility logits $z_{r_i, a}$ via non-resetting Leaky Integrator (LI) cross-attention between robot embedding $h_{r_i}$ and all candidate action nodes $a \in \{\text{Pick}(task_j), \text{Deliver}(intake_k), \text{Hold}\}$.
   * Apply hard feasibility masks (`-inf` for full capacity on Pick, empty matching cargo on Deliver, or zero unreserved bay stock).
   * Sample $a_i \sim \text{Categorical}(\text{softmax}(z_{r_i}))$ during training (or $\arg\max$ during deterministic eval), **immediately update the temporary reservation mask**, and proceed to $r_{i+1}$.
   * *Result:* Exact joint log-probability $\log \pi_\theta(\mathbf{a}|s) = \sum_i \log \pi_\theta(a_i | s, a_{<i})$, guaranteed collision-free reservations, native multi-box routing for `capacity > 1` heavy carriers, and zero train–test mismatch.
4. **Decoupled Value Critic (Non-Spiking):**
   * Separate lightweight non-spiking HeteroGATv2 encoder + global attention pooling $\rightarrow$ MLP $\rightarrow V_\phi(s) \in \mathbb{R}$.
   * Prevents noisy value-regression surrogate gradients from destabilizing Actor firing thresholds.

---

## 4. Semi-MDP PPO & Two-Stage SysID Training Pipeline

### 4.1 Reward Function & Homeostasis Loss
At each event transition $k \rightarrow k+1$ spanning elapsed physical time $\Delta t_k$:
$$R_k = +10.0 \cdot N_{\text{delivered}} + 25.0 \cdot N_{\text{batches\_done}} - 0.5 \cdot \Delta t_k \cdot N_{\text{starving\_lines}} - 0.1 \cdot \sum_{i} d_{\text{assigned}, i}$$

* **Semi-MDP Time-Aware Discounting (GAE):**
  $$\gamma_k = \exp(-\alpha \Delta t_k), \quad \alpha = 0.015\text{ s}^{-1}$$
* **Total Optimizer Loss (PPO + Firing-Rate Homeostasis):**
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO\_clip}} + c_v \mathcal{L}_{\text{value}} - c_e \mathcal{H}(\pi_\theta) + \lambda_{\text{homeo}} \left(\bar{S} - \rho^*\right)^2$$
  where $\bar{S}$ is the batch mean firing rate across all spiking layers, $\rho^* = 0.15$ is the target sparsity, and $\lambda_{\text{homeo}} = 2.0$.

### 4.2 Stage A: Vectorized 2D Graph Twin Pre-Training (~30 min on RTX 5060 Ti)
* **Environment (`FactoryGraphGymEnv`):** 16 parallel workers (`SubprocVecEnv`), randomized topologies per episode ($4\text{–}10$ bays, $1\text{–}3$ Primary intakes, $N \in [3, 10]$ heterogeneous robots with `capacity` $\in \{1, 3\}$ and $v_{\max} \in [0.15, 0.45]\text{ m/s}$).
* **Optimizer:** AdamW, `lr = 3e-4` with cosine decay over `2,000,000` event steps, gradient norm clipping `0.5`, Truncated BPTT chunk length `32` events.

### 4.3 Stage B: Gazebo Harmonic System Identification & Domain Randomization (~60 min)
1. Execute 30–60 minutes of scripted multi-robot runs in headless Gazebo Harmonic (`Layout A`) under the MAPF Traffic Manager.
2. Log empirical distributions of:
   * Segment traversal time residuals $\Delta t_{\text{nav}} = t_{\text{actual}} - d/v_{\max}$,
   * Corridor intersection yield delays,
   * Docking convergence time and localization jitter.
3. Fit parametric noise distributions into `FactoryGraphGymEnv` (Domain Randomization) and run a 15-minute Stage A fine-tuning pass (`lr = 5e-5`, `300,000` steps).
4. Export final Actor to **ONNX** (`sgnn_actor_v1.onnx`) with explicit persistent membrane tensor I/O (`mem_in -> mem_out`) for **ONNX Runtime (CPU)** deployment.

---

## 5. Phased Execution Roadmap & Acceptance Gates

Antigravity must complete and verify each phase's **Definition of Done (DoD)** before advancing to the next phase.

| Phase | Deliverables | Verification Gate (DoD) |
| :--- | :--- | :--- |
| **Phase 1: Stack & Thin Client** | Port `khepera4-ros2-stack` (`spal-test`) URDF/SDF to ROS 2 Jazzy + Gazebo Harmonic; build `khepera4_thin_client` C++ bumper + `200 ms` watchdog; multi-robot namespace spawner (`/robot_0..N-1`). | 5 Khepera IVs spawn cleanly in Gazebo Harmonic with isolated TF trees (`robot_i/base_link`) under shared `/map`; cutting `cmd_vel` stops robot within `250 ms`. |
| **Phase 2: Worlds & MAPF Traffic** | Build `Layout A` and `Layout B` SDFs; implement `sdf_to_map.py`; build `factory_traffic_manager` (directed lane roadmap, spur locks, PBS/PIBT + Pure Pursuit/ORCA). | 6 robots execute 100 random back-to-back waypoint swaps in `Layout A` with **0 collisions** and **0 deadlocks**; RAM usage stays `< 6 GB`. |
| **Phase 3: MES Sim & Baselines** | Build `factory_mes_sim` (Primary buffer depletion, atomic inventory locks, multi-box cargo manifest, RViz `MarkerArray`); implement **Greedy**, **EDF-Hungarian**, and **OR-Tools CP-SAT (`50 ms` cap)** dispatchers. | All 3 baselines complete 20-order stress tests in `Layout A` with exact BOM accounting and logged KPIs (Makespan, Starvation Time, Total Distance, Dispatch Latency). |
| **Phase 4: CT-SGNN & 2D Twin** | Implement `FactoryGraphGymEnv`, `HeteroData` builder, Continuous-Time LIF layers, Autoregressive Masked Pointer Decoder, Decoupled Critic, and Dense GATv2 ablation model. | Unit tests verify: (a) $\Delta t_k$ exponential membrane decay, (b) non-zero surrogate gradients through $T_{\text{sub}}=8$, (c) exact mask validity for `capacity=3` multi-box tours, (d) `> 3,000 env steps/s`. |
| **Phase 5: Training, SysID & Benchmarks** | Train CT-SGNN and Dense GATv2 via Semi-MDP PPO; run Gazebo SysID calibration + DR fine-tune; export `sgnn_actor_v1.onnx`; run full 30-seed benchmark suite. | ONNX CPU inference `< 1 ms`; mean firing rate $\bar{S} \in [0.10, 0.22]$; full Pareto table generated across all 4 suites below. |

---

## 6. Mandatory Verification & Benchmark Protocol

Every benchmark runs across **30 fixed random seeds**, reporting **Mean $\pm$ 95% Confidence Interval** and Wilcoxon signed-rank p-values.

### Required Baselines
1. **Greedy Nearest-Robot** (lower-bound sanity check)
2. **Urgency-Weighted EDF-Hungarian** ($C_{ij} = \alpha \hat{t}_{ij} - \beta \cdot \text{urgency}_j$)
3. **OR-Tools CP-SAT Solver** (rolling-horizon exact solver, `50 ms` wall-clock limit)
4. **Dense Non-Spiking GATv2 Ablation** (identical graph schema, decoder, critic, and PPO budget; ReLU/SiLU activations)

### Required Test Suites
1. **Suite 1 — Nominal Primary Throughput (`Layout A`, $N=5$ Homogeneous):** Bursty multi-blend orders; evaluate Makespan and Primary Line Starvation Time.
2. **Suite 2 — Zero-Shot Layout Generalization (`Layout B`, Unseen, No Retraining):** Relocated U-shaped racks and intakes; verify zero code/weight changes.
3. **Suite 3 — Out-of-Distribution Scaling & Heterogeneous Swarm ($N = 12 \rightarrow 20$):** Mixed fleet of fast Khepera IV scouts (`cap=1, v=0.35 m/s`) and heavy carriers (`cap=3, v=0.20 m/s`) beyond the Stage A training range ($N \le 10$). Verify multi-box batching on heavy carriers.
4. **Suite 4 — Mid-Aisle Fault Injection:** Inject sudden robot stall while carrying a bottleneck ingredient (e.g., Casing) inside a corridor. Verify atomic lock rollback, MAPF rerouting around the stalled obstacle, and dynamic task reassignment.

### Reported Efficiency Metrics (Research Justification for SNN)
For CT-SGNN vs. Dense GATv2, log and compare:
* **Task KPIs:** Makespan (s), Primary Starvation Time (s), Fleet Distance (m).
* **Neuromorphic Efficiency:** Mean Firing Rate ($\bar{S}$), **Synaptic Operations (SynOps)** per decision vs. **MACs/FLOPs** of Dense GATv2, and theoretical energy ratio ($E_{\text{AC}} \approx 0.9\text{ pJ}$ vs. $E_{\text{MAC}} \approx 4.6\text{ pJ}$ at 45nm CMOS, Horowitz 2014).
* **Runtime Performance:** P95 wall-clock dispatch latency (ms) on ONNX Runtime CPU.