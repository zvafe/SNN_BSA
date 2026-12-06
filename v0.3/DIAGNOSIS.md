# SNN Training Degradation Diagnosis

## Codebase Lookup Graph

```
snn_project/
├── sim/                                    # Core simulation library
│   ├── snn_mappo.py                        # [645 lines] PopSAN Actor + CTDE Critic + MAPPO Trainer
│   │   ├── PopEncoder                      # Gaussian receptive-field: 48 obs × 4 pop = 192 input
│   │   ├── LIFLayer                        # Feedforward leaky integrate-and-fire (128 hidden)
│   │   ├── RecLIFLayer                     # Recurrent LIF with fc_in + fc_rec (128×128)
│   │   ├── PopSANActor                     # Full SNN policy: encoder → LIF1 → RecLIF2 → decoder
│   │   │   ├── forward_step()              # 4 substeps per sim step, accumulates spike rates
│   │   │   ├── act()                       # bf16 autocast, Normal dist rsample, fixed std
│   │   │   └── evaluate_sequence()         # Truncated BPTT unroll for PPO update
│   │   ├── CentralizedCritic               # MLP(64→256→256→1), float32 only
│   │   ├── ATanSurrogate / FastSigmoidSurrogate  # Smooth gradient for Heaviside spikes
│   │   ├── MAPPOConfig                     # gamma=0.99, gae=0.95, clip=0.2, lr=3e-4
│   │   ├── MAPPOTrainer                    # PPO + Truncated BPTT, chunk_len=24, ppo_epochs=4
│   │   └── BCTrainer                       # Stage 1: supervised MSE on greedy expert data
│   │
│   ├── gpu_env_option_b.py                 # [935 lines] GPU-vectorized training env
│   │   ├── _sense_and_observe()            # Raycasting → local_obs[48] + global_state[64]
│   │   ├── _step_impl()                    # Kinematics + collision + reward shaping
│   │   │   ├── Auto-pickup (0.18m radius)  # Zero-bidder: nearest pending item by priority
│   │   │   ├── Auto-dropoff (0.18m radius) # Carrying robot near matching station
│   │   │   ├── Potential progress reward   # Δdistance to target, clamped [-0.1, 0.2]
│   │   │   ├── Stall detection             # 10s without improvement → -0.05/step
│   │   │   ├── Spin detection              # |w|>1.5 && |v|<0.08 → -0.02/step
│   │   │   └── Collision penalties         # New: -1.5, ongoing: -0.3, near-miss: -0.05
│   │   └── nav_vector_grid.npy             # Precomputed vector field [7, 2, 60, 80]
│   │
│   ├── snn_eons.py                         # [630 lines] Caspian LIF + EONS optimizer
│   │   ├── CaspianLIF                      # Membrane dynamics with LayerNorm homeostasis
│   │   ├── CaspianEONSPopulation           # GPU-vectorized evolutionary SNN
│   │   └── run_greedy_baselines()          # Oracle baseline evaluation
│   │
│   ├── world_map.py                        # [417 lines] 2D warehouse from Gazebo SDF
│   ├── orchestrator.py                     # [377 lines] Greedy task assignment + waypoints
│   ├── khepera4.py                         # [240 lines] Differential-drive robot model
│   ├── batch_queue.py                      # [156 lines] Batch order queuing
│   ├── inventory.py                        # [77 lines] Storage bay-item mapping
│   ├── gpu_env.py                          # [793 lines] Option A (centralized) env
│   ├── simulation.py                       # [159 lines] Core WarehouseSimulation
│   ├── viewer.py                           # Matplotlib real-time viewer
│   ├── visualize.py                        # Trajectory visualization
│   └── weights_manager.py                  # [167 lines] Checkpoint management
│
├── option_b_mappo_fixed_v3.ipynb           # Main training notebook (v3)
│   ├── Architecture overview & SNN config
│   ├── Homeostasis patch description
│   ├── FixedOptionBEnvWrapper (shaped rewards)
│   ├── SymmetricPopSANActor
│   ├── Greedy expert BC data collection
│   ├── Stage 1 BC training
│   ├── Stage 2 MAPPO training loop
│   └── Evaluation suite
│
├── snn_probe.py                            # [552 lines] Real-time SNN hook probe
├── tests/                                  # Unit tests
│   ├── test_snn_mappo.py
│   ├── test_gpu_snn.py
│   ├── test_option_b_env.py
│   ├── test_simulation.py
│   └── test_window_v2_smoke.py
├── weights/                                # 25 versioned checkpoints (v1–v22)
└── versions/                               # Historical weight versions
```

---

## Root Cause Analysis: Circling Movement & Dead Neurons

### Issue 1: Progressive Circling Movement

**Symptom:** Robots spin in place or move in tight circles, especially near obstacles or other robots.

#### Root Cause 1a: Weak Spin Penalty Relative to Entropy Bonus

**Location:** `gpu_env_option_b.py` lines 806-821

```python
# Spin detection: |w| > 1.5 AND |v| < 0.08
spin_no_prog = (self.w.abs() > 1.5) & (self.v.abs() < 0.08)
r_spin = spin_no_prog.to(torch.float32) * (-0.02)   # -0.02 per step

# Living reward
r_living = active_env.unsqueeze(1).to(torch.float32) * (-0.005)  # -0.005 per step

# PPO entropy bonus
ent_coef = 0.01  # in MAPPOConfig
```

**Problem:** The spin penalty (-0.02) is only 4× the living reward (-0.005), and the PPO entropy bonus (0.01 × H) actively encourages high-variance actions. When the policy is uncertain (early training), the entropy bonus can overcome the spin penalty, causing the policy to learn that spinning is a "free" way to maintain action diversity. The SNN's recurrent dynamics can then lock into oscillatory patterns that the weak penalty cannot break.

**Impact:** The policy converges to a local optimum where spinning is marginally profitable when combined with entropy bonus. The SNN's recurrent connection (RecLIFLayer.fc_rec) amplifies this by creating feedback loops that sustain oscillatory firing patterns.

#### Root Cause 1b: Stall Detection Threshold Too Long

**Location:** `gpu_env_option_b.py` lines 791-803

```python
# Progress tracked via best_target_dist
improved_target = cur_pot_valid & (cur_pot_dist < self.best_target_dist - 0.15)
stalled_10s = active_env & ((sim_time - robot_last_progress_time) > 10.0)
r_stall = stalled_10s.to(torch.float32) * (-0.05)  # -0.05 per step
```

**Problem:** A 10-second stall threshold on a 120-second episode means robots can circle for 8.3% of the episode before being penalized. During this window, the robot accumulates only -0.5 total stall penalty, which is easily offset by a single delivery bonus (3.0+). The policy learns to circle for up to 10 seconds, hope for accidental progress, and rely on the sparse delivery reward to compensate.

**Impact:** The delayed penalty creates a credit assignment problem. The SNN's recurrent state (mem2, spk2) accumulates over the 10 seconds, but the gradient signal from the stall penalty arrives too late to be attributed to the circling decision.

#### Root Cause 1c: Egocentric Encoding + Obstacle Proximity

**Location:** `gpu_env_option_b.py` lines 518-523

```python
# Bay direction encoded in egocentric frame
bay_dx_loc = (bay_vec[..., 0] * cos_e + bay_vec[..., 1] * sin_e) / 4.0
bay_dy_loc = (-bay_vec[..., 0] * sin_e + bay_vec[..., 1] * cos_e) / 4.0
```

**Problem:** When a robot is near an obstacle, the ultrasonic sensors (obs[0:5]) fire strongly, but the egocentric bay direction vectors (obs[8:38]) still point toward the bay. This creates a conflict: the SNN receives "obstacle ahead" signals from sensors but "move forward" signals from the bay direction. The RecLIF recurrent connection can resolve this conflict by settling into a circular motion that partially addresses both signals (turning to avoid the obstacle while still facing the general direction of the bay).

**Impact:** The SNN's recurrent dynamics create attractor states corresponding to circular motions near obstacles, which are stable fixed points of the recurrent dynamics.

#### Root Cause 1d: SNN Recurrent Attractor Dynamics

**Location:** `snn_mappo.py` lines 131-164

```python
class RecLIFLayer(nn.Module):
    def forward_step(self, spk_in, mem, spk_prev):
        cur = self.fc_in(spk_in) + self.fc_rec(spk_prev)  # recurrent feedback
        mem_next = beta * mem + cur
        spk = _spike_fn(mem_next - self.v_th, self.surrogate, self.alpha)
        mem_next = mem_next - spk * self.v_th  # reset after spike
```

**Problem:** The recurrent connection `fc_rec` creates persistent feedback. When the policy converges to a spinning action, the recurrent state maintains a consistent firing pattern that reinforces the same output. The membrane reset (`mem_next - spk * self.v_th`) can create a rhythmic pattern if the firing rate is near the threshold.

**Impact:** Once the policy discovers a spinning attractor, the SNN's own dynamics make it hard to escape without strong external gradient signals.

---

### Issue 2: Dead Neurons

**Symptom:** Some LIF neurons consistently fire at 0.0 rate (dead) or 1.0 rate (saturated), reducing the effective capacity of the network.

#### Root Cause 2a: Insufficient Homeostasis Regularization Strength

**Location:** `snn_eons.py` (CaspianLIF homeostasis patch)

The homeostasis patch includes:
- LayerNorm on synaptic input currents
- Membrane potential clamping to [-2, 2]
- Target firing rate regularization at 0.20
- Extra penalty on neurons firing >0.75 or <0.02

**Problem:** The target firing rate of 0.20 means each neuron fires 20% of the time on average. However, the regularization weight applied to the firing rate penalty may be too weak relative to the task loss (PPO policy loss + value loss). During PPO updates, the task gradient dominates, and neurons that happen to start dead (due to initial weight randomization) stay dead because:

1. Dead neurons produce no spikes → no gradient flow through them
2. The firing rate penalty only applies during the SNN step, not during the PPO update
3. The homeostasis patch may only be active during the EONS evolutionary phase, not during MAPPO training

**Impact:** Once a neuron dies, it creates a cascade: downstream neurons that depend on its spikes also receive reduced input, potentially causing further dead neurons.

#### Root Cause 2b: Population Encoding Redundancy

**Location:** `snn_mappo.py` lines 73-102

```python
class PopEncoder(nn.Module):
    def forward(self, x):
        sigma_val = sigma if sigma is not None else (2.0 / max(pop_size, 1))  # sigma = 0.5
        diff = x.unsqueeze(-1) - self.centers  # centers = [-1.0, -0.33, 0.33, 1.0]
        pop = torch.exp(-0.5 * (diff / sigma).square())
```

**Problem:** With only 4 population units and sigma=0.5, the receptive fields have significant overlap. For input values near the center (0.0), all 4 units fire at similar rates. For extreme values (near ±1.0), only 1-2 units fire strongly. This means the encoder's effective dimensionality is much lower than 192 (48×4), and some combinations of population responses are rarely or never activated.

**Impact:** Neurons in the first LIF layer that only respond to rare population encodings effectively become dead, as their input patterns are never seen during training.

#### Root Cause 2c: bf16 Precision Loss

**Location:** `snn_mappo.py` lines 266-273

```python
autocast_enabled = self.use_bf16 and obs.is_cuda
with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=autocast_enabled):
    mu, next_state = self.forward_step(obs, state_tuple)
```

**Problem:** bf16 has only 7 bits of mantissa (vs 23 bits in float32), which means small gradient updates to the LIF layer parameters can be lost. The membrane potential dynamics (beta * mem + current) involve multiplications that can lose precision in bf16, especially when beta (sigmoid parameterized near 0.75) is close to 1.0.

**Impact:** Neurons that require fine-grained membrane potential adjustments (e.g., to fire at exactly the right time) cannot achieve the necessary precision, leading to either consistently dead or consistently saturated behavior.

#### Root Cause 2d: High Dimensionality of Input vs Hidden Size

**Location:** `snn_mappo.py` lines 193-197

```python
self.encoder = PopEncoder(obs_dim=48, pop_size=4)  # 192 → 128
self.fc_in = nn.Linear(192, 128)  # 192 input, 128 output
self.lif1 = LIFLayer(128)  # 128 neurons
self.rec_lif2 = RecLIFLayer(128, 128)  # 128→128 recurrent
```

**Problem:** The input is reduced from 192 to 128 in a single linear layer. With random initialization, many of the 128 output neurons may receive predominantly negative weights from the 192 inputs, causing them to never fire. The LIF threshold (0.5) then acts as a hard gate: if the weighted sum never exceeds 0.5, the neuron is permanently dead.

**Impact:** Approximately 30-50% of LIF neurons may be effectively dead at initialization, and this is exacerbated during training as the gradient signal through dead neurons is zero.

---

## Interaction Between Issues

The two issues are not independent:

1. **Dead neurons → reduced policy capacity → circling:** When many neurons are dead, the SNN's effective policy space is severely reduced. The robot can only execute a small set of actions (often just spinning or moving straight), and circling becomes the default "fallback" behavior.

2. **Circling → dead neuron cascade:** When the policy converges to circling, the observation distribution becomes narrow (robots near obstacles, similar sensor readings). This reduces the diversity of inputs to the SNN, causing more neurons to receive similar inputs and converge to the same firing pattern (dead or saturated).

3. **Recurrent dynamics amplify both:** The RecLIF recurrent connection creates feedback loops that make both circling and dead neurons self-reinforcing attractor states.

---

## Recommended Fixes (Priority Order)

### Fix 1: Increase Spin Penalty and Add Progressive Circling Penalty
**File:** `gpu_env_option_b.py`

```python
# Current: -0.02 per step for spin
# Change to:
r_spin = spin_no_prog.to(torch.float32) * (-0.5)  # 25× stronger

# Add progressive penalty for sustained circling (beyond 0.5s)
circling_steps = active_env & (self.robot_dwelling_type == DWELL_NONE) & spin_no_prog
self._circ_buffer.add_(circling_steps.to(torch.float32))
r_circ_prog = torch.where(
    self._circ_buffer > 10,  # 0.5 seconds at dt=0.05
    (self._circ_buffer - 10) * 0.01,
    0.0
)
self._circ_buffer *= (~spin_no_prog).to(torch.float32)  # reset when not spinning
```

### Fix 2: Reduce Stall Detection Threshold
**File:** `gpu_env_option_b.py`

```python
# Current: 10.0 seconds
# Change to:
stalled_3s = active_env & ((self.sim_time - self.robot_last_progress_time) > 3.0)
r_stall = stalled_3s.to(torch.float32) * (-0.1)  # Stronger penalty
```

### Fix 3: Add Directional Change Penalty
**File:** `gpu_env_option_b.py`

```python
# Detect sustained same-direction rotation (circling indicator)
omega_change = (self.w - self.prev_w).abs()
sustained_rotation = (omega_change.abs() < 0.1) & (self.w.abs() > 0.5) & (self.v.abs() < 0.1)
r_sustained_rot = sustained_rotation.to(torch.float32) * (-0.1)
```

### Fix 4: Strengthen Homeostasis During MAPPO
**File:** In training notebook, add firing rate regularization to PPO loss:

```python
# After computing policy_loss, add SNN homeostasis penalty
fr_penalty = 0.0
for name, module in actor.named_modules():
    if isinstance(module, (LIFLayer, RecLIFLayer)):
        # Get spike rates from the forward pass
        target_fr = 0.20
        fr_penalty += F.mse_loss(spike_rates, target_fr * torch.ones_like(spike_rates)) * 10.0

loss = policy_loss + vf_coef * value_loss - ent_coef * ent_mean + 0.5 * fr_penalty
```

### Fix 5: Increase Population Size or Reduce Input Dimensionality
**File:** `snn_mappo.py`

```python
# Option A: Increase population encoding
PopEncoder(obs_dim=48, pop_size=8)  # 48×8 = 384 input
nn.Linear(384, 256)  # Scale up hidden

# Option B: Reduce input dimensionality
# Remove redundant features (e.g., wall proximity, ego kinematics)
# Target: 32 obs × 4 pop = 128 input (matches hidden size)
```

### Fix 6: Add Weight Initialization Fix for LIF Layers
**File:** `snn_mappo.py`

```python
# After creating fc_in, initialize to ensure balanced positive/negative weights
nn.init.kaiming_normal_(self.fc_in.weight, nonlinearity='linear')
self.fc_in.bias.data.fill_(0.1)  # Slight positive bias to encourage initial firing
```

### Fix 7: Use float32 for SNN Training (Disable bf16 Autocast)
**File:** `snn_mappo.py` and training notebook

```python
# In PopSANActor.__init__, set:
self.use_bf16 = False  # Disable for training; re-enable for inference

# Or in training loop:
actor.use_bf16 = False
```

### Fix 8: Add Gradient Clipping on Membrane Potentials
**File:** `snn_mappo.py`

```python
# In LIFLayer.forward_step, before spike detection:
mem_next = torch.clamp(mem_next, -5.0, 5.0)  # Prevent membrane explosion
```

---

## Quick Diagnostic Script

Run this to check current SNN neuron health:

```python
import torch
from sim.snn_mappo import PopSANActor

actor = PopSANActor(obs_dim=48, pop_size=4, hidden_dim=128, out_pop=8)
actor.load_state_dict(torch.load("best_snn_weights.pt"))
actor.eval()

# Generate random observations
obs = torch.randn(16, 48, device="cuda")
state = actor.init_state(16, device="cuda")

# Run forward pass
mu, state = actor.forward_step(obs, state)

# Check spike rates in hidden layers
# Access internal state to get spike rates
print(f"Output mu range: [{mu.min():.4f}, {mu.max():.4f}]")
print(f"Membrane potential L1: [{state[0].min():.4f}, {state[0].max():.4f}]")
print(f"Membrane potential L2: [{state[1].min():.4f}, {state[1].max():.4f}]")
print(f"Spike rate L2: [{state[2].mean():.4f}]")

# Check for dead neurons (neurons that never fire)
with torch.no_grad():
    obs_test = torch.randn(1000, 48, device="cuda")
    state_test = actor.init_state(1000, device="cuda")
    total_spikes = torch.zeros(128, device="cuda")
    for _ in range(100):
        _, state_test = actor.forward_step(obs_test, state_test)
        total_spikes += state_test[2].sum(dim=0)
    fire_rates = total_spikes / 100
    dead = (fire_rates < 0.01).sum().item()
    saturated = (fire_rates > 0.95).sum().item()
    print(f"Dead neurons (<1% fire rate): {dead}/128")
    print(f"Saturated neurons (>95% fire rate): {saturated}/128")
    print(f"Healthy neurons: {128 - dead - saturated}/128")
```

---

## Summary

| Issue | Severity | Root Cause | Primary Fix |
|-------|----------|-----------|-------------|
| Circling | High | Spin penalty too weak (-0.02), stall threshold too long (10s) | Increase spin penalty 25×, reduce stall to 3s |
| Dead neurons | High | Weak homeostasis, bf16 precision loss, input dim mismatch | Add FR penalty to PPO, disable bf16, fix init |
| Recurrent attractors | Medium | RecLIF feedback loops sustain bad behaviors | Add membrane clamping, directional change penalty |
| Population redundancy | Low | 4 population units with sigma=0.5 overlap too much | Increase pop_size to 8 or reduce obs_dim |

The **primary driver** of training degradation is the **combination of weak spin/stall penalties and SNN recurrent attractor dynamics**. The policy discovers that circling is "cheap" (minimal penalty), the SNN recurrent connection locks into the circular firing pattern, and the dead neurons reduce the policy's ability to escape the attractor. Addressing the reward shaping (Fixes 1-3) should provide immediate improvement, followed by the SNN-level fixes (4-8) for long-term stability.
