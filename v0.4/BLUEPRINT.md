# v0.4 Engineering Blueprint: snnTorch SGNN Orchestrator & Modular Command Interpreter

**Status:** Design Specification (`v0.4/BLUEPRINT.md`)  
**Stack:** `PyTorch 2.x` + `snnTorch` + `PyTorch Geometric` + `Google OR-Tools / SciPy (Hungarian + A*)`  
**Compute:** RTX 5060 Ti (16.6 GB VRAM, full GPU available when `llama-server` is not active)

---

## 0. Why v0.4 Pivots from v0.3

From [HANDOFF_20261202.md](../v0.3/HANDOFF_20261202.md), [DIAGNOSIS.md](../v0.3/DIAGNOSIS.md), and [EVALUATION_SUMMARY.md](../v0.3/EVALUATION_SUMMARY.md), v0.3 failed due to four structural issues:

1. **Low-level motor control by SNN caused circling & jerking:** Having the SNN output `(v, w)` velocities directly led to spinning local optima (weak spin penalty `-0.02` vs PPO entropy bonus `0.01`) and oscillatory recurrent feedback.
2. **Catastrophic policy collapse under RL:** Recurrent LIF membrane potentials (`mem1`, `mem2`) diverged into stuck attractor states whenever PPO/IBC/curriculum updates shifted the input distribution (`0.75 -> 0.00–0.10`).
3. **Train–test / reward fragility:** Modifying reward scales or fine-tuning destabilized membrane equilibrium.
4. **Myopic greedy baseline comparison:** Greedy nearest-robot assignment struggles in multi-robot coordination and bottleneck scenarios (`12/36` on `large_5batch`), whereas an intelligent orchestrator can coordinate multiple robots globally.

### v0.4 Core Pivot
- **Decouple orchestration from steering:** The `snnTorch` **Spiking GNN (SGNN)** no longer drives wheel/velocity commands. It acts purely as a **high-level centralized orchestrator** for:
  1. **Coordinated Task Allocation** (assigning fetch orders to robots globally).
  2. **Hybrid Graph-Guided Waypoint Generation** (streaming receding-horizon `(x, y)` waypoints with `MOVE` / `LOAD` / `UNLOAD` actions and adjustable coarseness).
- **Deterministic Low-Level Command Interpreter:** A modular `CommandInterpreter` executes waypoint queues on a simplified **2D holonomic dot simulation** (and can be swapped for a `ROS2Interpreter` node later without changing the SGNN).

---

## 1. Non-Negotiable Invariants

1. **snnTorch Stateful Membranes:** Membrane potentials persist across scheduling ticks within an episode and are **reset only on `env.reset()`**.
2. **No Spike Penalty in RL Reward:** Never add `-c * N_spikes` to the environment reward. Enforce firing-rate sparsity exclusively via a **differentiable auxiliary homeostasis loss** in the optimizer step.
3. **Train–Test Decoder Consistency:** Use the exact same autoregressive/masked pointer assignment head during both training and evaluation.
4. **Clean Separation of Concerns:** The SGNN outputs `WaypointCommand` streams only; it never outputs `(v, w)` motor commands.
5. **GPU-First Vectorization:** Keep the 2D dot environment and SGNN batching vectorized on GPU to utilize the RTX 5060 Ti.

---

## 2. System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    snnTorch SGNN Orchestrator                           │
│                                                                         │
│  Heterogeneous Graph: [Robots] ── [Tasks/Items] ── [Stations] ── [Map]  │
│         │                                                               │
│         ├─► Head 1: Masked Pointer Task Allocator (1-to-1 + preemption) │
│         └─► Head 2: Hybrid Graph-Guided Waypoint Generator (x, y, act)  │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ Stream: WaypointCommand(robot_id, x, y, action, speed_hint)
                                   │ (adjustable coarseness / horizon stride)
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│               Modular CommandInterpreter (Abstract ABC)                 │
│                                                                         │
│  ├── DotInterpreter (v0.4 Sim): Holonomic 2D circles (r=0.20m)          │
│  └── ROS2Interpreter (Future):  Nav2 / cmd_vel action bridge            │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │ RobotState feedback (pos, vel, carrying, status)
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     2D Dot Warehouse Simulator                          │
│  Reuses: world_map.py, batch_queue.py, inventory.py                     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Component Specifications

### 3.1 Heterogeneous Graph & `snnTorch` SGNN (`sim/sgnn_orchestrator.py`)
- **Node Types:**
  - `robot`: `(x, y, vx, vy, carrying_flag, assigned_task_dist, idle_time)`
  - `task`: `(pickup_x, pickup_y, dropoff_x, dropoff_y, priority, wait_time, assigned_flag)`
  - `station`: `(x, y, queue_len, station_type)`
  - `roadmap`: Topological corridor/intersection nodes extracted from `world_map.py` (`x, y, clearance, congestion_count`)
- **Edges:**
  - `robot ↔ task` (Euclidean & topological distance features)
  - `robot ↔ robot` (relative displacement, proximity warning)
  - `robot ↔ roadmap` & `roadmap ↔ roadmap` (corridor connectivity & edge occupancy)
  - `task ↔ station` (destination binding)
- **Spiking Backbone (`snnTorch`):**
  - Hetero-GNN message passing layers (`PyTorch Geometric`) interleaved with `snntorch.Leaky` (LIF) / `snntorch.RLeaky` layers using `ATan` or `FastSigmoid` surrogate gradients.
  - Multiple internal simulation substeps ($T_{\text{sub}} = 4$) per orchestrator decision tick, accumulating spike rates for downstream heads while preserving membrane state across ticks.

### 3.2 Task Allocation Head (1-to-1 with Preemption)
- **Mechanism:** Masked pointer / Sinkhorn-attention scorer over `robot × pending_task` pairs.
- **Rules:**
  - Every decision tick, the SGNN may assign or reassign **unloaded** robots to pending fetch tasks.
  - **Loaded** robots remain locked to their current delivery until `UNLOAD` completes.
  - Task node embeddings incorporate lookahead context of the remaining order queue so the SGNN learns global coordination (e.g., sending Robot B to a far cluster while Robot A clears nearby items, avoiding multi-robot deadlocks).

### 3.3 Hybrid Graph-Guided Waypoint Streamer & Coarseness
- **Mechanism:**
  - The SGNN uses the topological `roadmap` graph for global corridor routing, then predicts **continuous `(x, y)` waypoints** (expressed as corridor-bounded lateral offsets around the selected topological path) over a receding horizon of $H$ steps.
  - Each step is emitted as a `WaypointCommand`:
    ```python
    @dataclass
    class WaypointCommand:
        robot_id: int
        x: float
        y: float
        action: Literal["MOVE", "LOAD", "UNLOAD"]
        speed_hint: float = 1.0
    ```
- **Adjustable Coarseness:**
  - Controlled by a `coarseness` parameter (minimum waypoint spacing $\Delta d_{\min}$ / horizon stride).
  - High coarseness (deployment/ROS 2): emits sparse key turns + `LOAD`/`UNLOAD` stops (`go to (x1, y1) -> go to (x2, y2) LOAD -> go to (x3, y3) UNLOAD`).
  - Fine coarseness (dense avoidance): emits tighter receding-horizon points for lane-passing in narrow corridors.

### 3.4 Modular Low-Level Command Interpreter (`sim/command_interpreter.py`)
- **Abstract Base Class (`CommandInterpreter`):**
  - `push_commands(robot_id: int, commands: list[WaypointCommand], replace: bool = True)`
  - `step(dt: float) -> dict[int, RobotState]`
  - `clear(robot_id: int)`
- **Implementations:**
  1. `DotInterpreter`: Steers holonomic 2D circles (`radius = 0.20 m`, `max_v = 0.55 m/s`) straight toward the active waypoint in the queue, triggers `LOAD`/`UNLOAD` within `0.18 m` of the target bay/station, and advances the queue.
  2. `ROS2Interpreter` (stub): Translates `WaypointCommand` queues into ROS 2 `NavigateToPose` / action-server goals for future physical/Gazebo deployment.

### 3.5 2D Dot Warehouse Simulator (`sim/dot_sim.py`)
- **Reused Modules:** `world_map.py` (walls, storage racks, stations), `batch_queue.py` (order batches), `inventory.py` (bay-item mapping).
- **Physics & Collisions:**
  - Holonomic 2D circles (`r = 0.20 m`), no differential-drive kinematics or wheel slippage.
  - Wall/rack collision: hard position clamping/blocking along obstacle normals.
  - Robot–robot collision: soft separation push-back + collision penalty to train the SGNN to route around peers.

---

## 4. Stabilized Training & Evaluation Pipeline

### 4.1 Two-Stage Training (Fixing v0.3 Collapse)
1. **Stage 1 — Behavior Cloning (BC) Warm-Start:**
   - **Teacher:** Global assignment via `OR-Tools` / `scipy.optimize.linear_sum_assignment` (Hungarian) on true topological shortest-path costs + `A*` corridor waypoints with lateral clearance offsets.
   - Train the SGNN with supervised cross-entropy (for task pointer) + smooth L1 (for continuous waypoints) + firing-rate homeostasis loss.
2. **Stage 2 — Stabilized MAPPO Fine-Tuning:**
   - **Truncated BPTT** over orchestrator decision chunks (e.g., `chunk_len = 16`).
   - **Auxiliary Homeostasis Loss:** Target firing rate $\rho^* \approx 0.15$–$0.25$ on all LIF layers to prevent dead neurons and runaway membrane saturation.
   - **Stability Guards:** Gradient norm clipping (`max_grad_norm = 0.5`), cosine LR decay (`1e-4 -> 1e-5`), KL-divergence early stopping per PPO epoch, and **no** spin/velocity hacks needed because steering is handled by `DotInterpreter`.

### 4.2 Benchmark & Success Criteria
- **Baseline:** Myopic Greedy Orchestrator (nearest idle robot to nearest pending item + shortest `A*` path).
- **Metrics:**
  - Delivery completion rate (%)
  - Makespan (time to complete batch)
  - Robot–robot collision / near-miss count
  - Average throughput (items/min)
- **Target Scenarios:** Standard unseen seeds (`9001–9003`) **plus** multi-robot bottleneck corridors and multi-batch congestion scenarios where myopic greedy deadlocks or wastes travel time.

---

## 5. v0.4 Codebase Reorganization Plan

| Action | Files in `v0.4/` |
| :--- | :--- |
| **Keep & Reuse** | `sim/world_map.py`, `sim/batch_queue.py`, `sim/inventory.py`, `sim/viewer.py`, `sim/visualize.py` |
| **Archive / Remove** | Old velocity-control SNN & Option A/B/EONS files (`gpu_env.py`, `gpu_env_option_b.py`, `fixed_option_b_wrapper.py`, `snn_eons.py`, `snn_mappo.py`, `khepera4.py`) into `v0.4/archive/` or delete |
| **New Core Modules** | `sim/command_interpreter.py`, `sim/dot_sim.py`, `sim/roadmap.py`, `sim/sgnn_orchestrator.py`, `sim/teacher_ortools.py` |
| **Training & Eval** | `train_sgnn.py`, `evaluate_v04.py`, `tests/test_dot_sim.py`, `tests/test_command_interpreter.py`, `tests/test_sgnn_forward.py` |
