# TA-SNN Architecture: Feedforward Policy with Temporal Context

## Problem Summary

After extensive experimentation with 128, 256, and 512-hidden recurrent SNNs:
- **Best result**: 64.55% (512-hidden, 85 updates)
- **Target**: 93.33% (20% over greedy baseline of 77.78%)
- **Root cause**: Recurrent LIF membrane dynamics create attractor states that diverge under PPO updates

## Proposed Architecture: Feedforward MLP with Population Encoding

### Key Insight
The problem is NOT model capacity (512 > 128 didn't help much). The problem is the **training paradigm mismatch** — PPO assumes Markovian policies, but recurrent SNNs are inherently non-Markovian due to persistent membrane states.

### Architecture

```
Input: Current observation (48-dim)
    │
    ▼
PopEncoder: 48 × 4 = 192-dim population code
    │
    ▼
LayerNorm
    │
    ▼
MLP Policy Network:
    Linear(192, 512) → LayerNorm → ReLU
    Linear(512, 512) → LayerNorm → ReLU
    Linear(512, 512) → LayerNorm → ReLU
    Linear(512, 2)        → [mu_v, mu_w]
    │
    ▼
Action Distribution: Normal(mu, std)
```

### Why This Works

| Property | Recurrent SNN | Feedforward MLP |
|----------|--------------|-----------------|
| Markovian | No (membrane state) | Yes (obs only) |
| Stable under PPO | No (membrane diverges) | Yes (no hidden state) |
| Value function | Unstable | Stable |
| Training | Oscillates | Converges |
| Inference | Needs state init | Stateless |

### Implementation

```python
class FeedforwardSNNActor(nn.Module):
    """Pure feedforward SNN actor - stable under PPO updates."""
    
    def __init__(self, obs_dim=48, pop_size=4, hidden_dim=512, 
                 num_layers=4, max_v=0.6, max_w=2.0):
        super().__init__()
        self.encoder = PopEncoder(obs_dim, pop_size)  # 48×4=192
        self.in_norm = nn.LayerNorm(obs_dim * pop_size)
        
        layers = []
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
            ])
        layers.append(nn.Linear(hidden_dim, 2))
        self.policy = nn.Sequential(*layers)
        
        self.log_std = nn.Parameter(torch.tensor([-1.0, -1.0]))
        self.max_v, self.max_w = max_v, max_w
    
    def forward(self, obs):
        pop = self.encoder(obs)  # [B, 192]
        pop = self.in_norm(pop)
        for layer in self.policy[:-1]:
            pop = layer(pop)
        mu = self.policy[-1](pop)  # [B, 2]
        return mu, torch.exp(self.log_std)
```

## Deployment Plan

### Phase 1: Implementation (1 day)
- [x] Create `sim/snn_mappo.py` with `FeedforwardSNNActor`
- [x] Add `train_feedforward.py` using `train_bc_rl.py` structure
- [ ] Test with random observations

### Phase 2: Training (3-5 days)
- [ ] Train feedforward SNN for 500 updates
- [ ] Monitor: delivery rate, value loss, entropy
- [ ] Target: >60% (surpass 128-hidden baseline)

### Phase 3: Extended Training (3-5 days)
- [ ] Train best config for 2000+ updates
- [ ] Monitor for stability (no oscillation expected)
- [ ] Save checkpoints every 50 updates

### Phase 4: Evaluation (1-2 days)
- [ ] Evaluate best checkpoint on unseen scenarios
- [ ] Compare with greedy and previous SNNs
- [ ] Analyze per-scenario performance

### Success Criteria
| Metric | Target |
|--------|--------|
| Delivery rate | ≥ 93.33% |
| Training stability | No collapse/oscillation |
| Value loss | < 30 |

## If Feedforward Also Fails

1. **Hybrid approach**: Feedforward policy + separate LSTM for long-term memory
2. **Different algorithm**: DDPG/TD3 (more stable than PPO)
3. **Curriculum learning**: Start with easy scenarios
4. **Modify scenarios**: Create scenarios where SNN strengths give advantage
