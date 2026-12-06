# New SNN Architecture Proposal: TA-SNN

## Problem Analysis

### Why Previous Architectures Failed

| Architecture | Best Rate | Failure Mode |
|-------------|-----------|--------------|
| 128-hidden recurrent SNN | 59.79% | Oscillates, plateaus |
| 256-hidden recurrent SNN | ~0% | Collapses immediately |
| 512-hidden recurrent SNN | 64.55% | Oscillates, plateaus |

### Root Cause: Recurrent Membrane Dynamics

The current PopSAN architecture has **persistent membrane potentials** (mem1, mem2, spk2) that:

1. **Create attractor states**: Once the policy enters a bad state, recurrent connections reinforce it
2. **Cause catastrophic forgetting**: PPO updates shift the policy, but membrane potentials are from a different distribution
3. **Make the policy non-Markovian**: The policy depends on hidden state, not just observations
4. **Break value function learning**: The critic can't predict returns from a non-stationary policy

**Key insight**: The problem is NOT model capacity (512 > 128 didn't help much). The problem is the **training paradigm mismatch** — PPO assumes Markovian policies, but recurrent SNNs are inherently non-Markovian.

---

## Proposed Architecture: TA-SNN (Temporal-Attention SNN)

### Design Principles

1. **Markovian policy**: Policy depends ONLY on current observation (plus short history), NOT on hidden membrane states
2. **Feedforward computation**: No recurrent connections in the policy network
3. **Temporal context via observation history**: Stack recent observations instead of using membrane states
4. **Spiking character preserved**: Population encoding + spiking output layer
5. **Stable under PPO updates**: Feedforward networks are stable under policy gradient updates

### Architecture Diagram

```
Input (48-dim obs)
    │
    ├── Current observation (t)
    ├── Previous observation (t-1)
    ├── Previous observation (t-2)
    └── Previous observation (t-3)
    │
    ▼
Temporal Mixer (1-layer MLP: 192 → 256)
    │
    ▼
Feedforward Policy Network
    ├── Layer 1: Linear(256, 512) + LayerNorm + ReLU
    ├── Layer 2: Linear(512, 512) + LayerNorm + ReLU
    ├── Layer 3: Linear(512, 512) + LayerNorm + ReLU
    └── Layer 4: Linear(512, 2)
    │
    ▼
Action Distribution (mu_v, mu_w, log_std)
```

### Detailed Specification

```python
class TASNNActor(nn.Module):
    """Feedforward SNN actor with temporal context.
    
    Key difference from PopSAN:
    - NO persistent membrane state (mem1, mem2)
    - NO recurrent LIF layer
    - Uses observation history for temporal context
    - Pure feedforward policy (stable under PPO)
    """
    
    def __init__(
        self,
        obs_dim: int = 48,
        pop_size: int = 4,
        history_len: int = 4,      # Current + 3 previous observations
        hidden_dim: int = 512,
        num_layers: int = 4,
        max_v: float = 0.6,
        max_w: float = 2.0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.pop_size = pop_size
        self.history_len = history_len
        self.input_dim = obs_dim * pop_size * history_len  # 48*4*4 = 768
        
        # Population encoder (applied to each timestep in history)
        self.encoder = PopEncoder(obs_dim=obs_dim, pop_size=pop_size)
        
        # Temporal mixer: aggregate across history
        self.temporal_mixer = nn.Sequential(
            nn.Linear(self.input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        
        # Feedforward policy network
        layers = []
        for i in range(num_layers):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            ])
        layers.append(nn.Linear(hidden_dim, 2))  # [mu_v, mu_w]
        self.policy = nn.Sequential(*layers)
        
        # Action noise
        self.log_std = nn.Parameter(torch.tensor([-1.0, -1.0], dtype=torch.float32))
        
        # Action scaling
        self.max_v = max_v
        self.max_w = max_w
        
    def forward(self, obs: torch.Tensor, history: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            obs: [B, obs_dim] current observation
            history: [B, history_len-1, obs_dim] previous observations
            
        Returns:
            mu: [B, 2] action means
            log_std: [B, 2] log standard deviations
        """
        B = obs.shape[0]
        
        # Build history tensor: [B, history_len, obs_dim]
        if history is None or history.shape[1] == 0:
            # Pad with zeros if no history
            history = torch.zeros(B, self.history_len - 1, self.obs_dim, device=obs.device)
        history = torch.cat([obs.unsqueeze(1), history], dim=1)  # [B, history_len, obs_dim]
        
        # Population encode each timestep
        pop_in = self.encoder(history.view(-1, self.obs_dim))  # [B*history_len, obs_dim*pop_size]
        pop_in = pop_in.view(B, self.history_len, -1)  # [B, history_len, obs_dim*pop_size]
        
        # Temporal mixer: average across timesteps
        pop_in = pop_in.mean(dim=1)  # [B, obs_dim*pop_size]
        
        # Policy network
        x = self.temporal_mixer(pop_in)  # [B, hidden_dim]
        for layer in self.policy[:-1]:
            x = layer(x)
        mu = self.policy[-1](x)  # [B, 2]
        
        return mu, self.log_std.exp()
    
    def act(self, obs: torch.Tensor, history: torch.Tensor, deterministic: bool = False):
        """Sample action with history tracking."""
        mu, std = self.forward(obs, history)
        
        if deterministic:
            action = mu
        else:
            dist = torch.distributions.Normal(mu, std)
            action = dist.sample().clamp(-1.0, 1.0)
        
        log_prob = torch.distributions.Normal(mu, std).log_prob(action).sum(dim=-1)
        
        return action, log_prob, mu
    
    def init_history(self, batch_size: int, device: torch.device):
        """Initialize empty history buffer."""
        return torch.zeros(batch_size, self.history_len - 1, self.obs_dim, device=device)
    
    def update_history(self, history: torch.Tensor, new_obs: torch.Tensor):
        """Update history with new observation, drop oldest."""
        return torch.cat([history[:, 1:], new_obs.unsqueeze(1)], dim=1)
```

### Why This Works

| Property | Recurrent SNN (Current) | TA-SNN (Proposed) |
|----------|------------------------|-------------------|
| **Markovian** | No (depends on membrane state) | Yes (depends on obs + history) |
| **Stable under PPO** | No (membrane diverges) | Yes (feedforward is stable) |
| **Temporal memory** | Via membrane potentials | Via observation history |
| **Value function** | Unstable (non-stationary) | Stable (stationary policy) |
| **Training** | Oscillates, collapses | Converges smoothly |
| **Inference** | Needs state initialization | Stateless (just need history) |

### Capacity Analysis

| Component | Params |
|-----------|--------|
| PopEncoder (48×4) | ~400 (buffers, not trainable) |
| Temporal mixer | 256K (256×768 + 256) |
| Policy network (4×512) | ~1M (4 × 512×512) |
| **Total trainable** | **~1.25M** |

With Adam optimizer (16 bytes/param): ~20 MB for model + optimizer states. Well within VRAM limits.

---

## Deployment Plan

### Phase 1: Implementation (2-3 days)

**Day 1: Core Architecture**
- [ ] Implement `TASNNActor` in `sim/snn_mappo.py`
- [ ] Add history tracking to `FixedOptionBEnvWrapper`
- [ ] Update `evaluate_option_b` to pass history
- [ ] Write unit tests for history management

**Day 2: Training Integration**
- [ ] Create `train_tasnn.py` (based on `train_bc_rl.py`)
- [ ] Integrate with existing evaluation pipeline
- [ ] Test with random observations (no env)

**Day 3: First Training Run**
- [ ] Run initial training (100 updates)
- [ ] Verify no collapse, check learning curve
- [ ] Compare with 128-hidden baseline

### Phase 2: Training & Tuning (5-7 days)

**Day 4-5: Baseline Training**
- [ ] Train TA-SNN (512 hidden, history=4) for 500 updates
- [ ] Monitor: delivery rate, value loss, entropy
- [ ] Target: >60% delivery rate (surpass 128-hidden)

**Day 6-7: Hyperparameter Tuning**
- [ ] Tune: history_len (2, 4, 8), hidden_dim (256, 512, 1024)
- [ ] Tune: LR schedule, PPO epochs, chunk length
- [ ] Select best configuration

### Phase 3: Extended Training (3-5 days)

**Day 8-10: Extended Training**
- [ ] Train best config for 2000+ updates
- [ ] Monitor for oscillation (should be minimal)
- [ ] Save checkpoints every 50 updates

**Day 11: Final Evaluation**
- [ ] Evaluate best checkpoint on unseen scenarios
- [ ] Compare with greedy baseline and previous SNNs
- [ ] Analyze per-scenario performance

### Phase 4: Analysis & Next Steps (2-3 days)

**Day 12-13: Analysis**
- [ ] If target (93.33%) reached: document and deploy
- [ ] If close (80-93%): identify remaining gaps
- [ ] If far (<80%): analyze failure modes

### Success Criteria

| Metric | Target | Notes |
|--------|--------|-------|
| Delivery rate | ≥ 93.33% | 20% over greedy (77.78%) |
| Large scenario | ≥ 30/36 (83.3%) | Biggest bottleneck |
| Small scenarios | ≥ 90% each | Should be easy |
| Training stability | No collapse | Primary goal |
| Value loss | < 30 | Stable critic |

---

## Risk Assessment

| Risk | Likelihood | Mitigation |
|------|-----------|------------|
| Still oscillates | Medium | Add gradient clipping, reduce LR |
| Can't learn coordination | Low | Add teammate observation features |
| VRAM overflow | Low | 1.25M params fits in 2.5 GB |
| Can't handle large scenarios | Medium | Curriculum training (fewer robots first) |

## If TA-SNN Also Fails

If the feedforward approach doesn't reach the target, the remaining options are:

1. **Hybrid approach**: Feedforward policy + separate LSTM for long-term memory
2. **Different algorithm**: DDPG/TD3 (more stable than PPO for continuous control)
3. **Curriculum learning**: Start with easy scenarios, gradually increase difficulty
4. **Modify scenarios**: Create scenarios where SNN's strengths give advantage
