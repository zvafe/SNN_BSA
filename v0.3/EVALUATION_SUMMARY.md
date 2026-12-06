# SNN vs Greedy Evaluation Summary

## Objective
Make SNN delivery rate exceed greedy baseline by ≥20% on unseen validation scenarios (seeds 9001-9003).

## Greedy Baseline
| Scenario | Delivered | Total | Rate |
|----------|-----------|-------|------|
| unseen_small_static | 7 | 7 | 100.0% |
| unseen_small_inject | 7 | 7 | 100.0% |
| unseen_large_5batch | 12 | 36 | 33.3% |
| **Average** | **26** | **50** | **77.78%** |

**Target (20% over greedy): 93.33%**

## SNN Best Result (v22 checkpoint)
| Scenario | Delivered | Total | Rate |
|----------|-----------|-------|------|
| unseen_small_static | 7 | 7 | 100.0% |
| unseen_small_inject | 6 | 7 | 85.7% |
| unseen_large_5batch | 14 | 36 | 38.9% |
| **Average** | **27** | **50** | **74.87%** |

- **Improvement over greedy: -3.7%** (SNN is worse)
- **Gap to 20% target: 0.1846** (needs 20 more items)

## Key Findings

### What's Working
1. **SNN already exceeds greedy on large_5batch** (14 vs 12 deliveries)
2. **Perfect on small_static** (7/7) - matches greedy
3. **Good on small_inject** (6/7) - close to greedy

### What's Holding SNN Back
1. **small_inject**: Missing 1 delivery (85.7% vs 100%)
2. **large_5batch**: Needs ~29 deliveries to hit target (currently 14/36)

### Training Challenges
1. **PPO fine-tuning causes catastrophic policy collapse** - all tested configurations resulted in delivery rates dropping from ~0.75 to ~0.10
2. **SNN recurrent dynamics are unstable** when reward structure changes
3. **Full retraining from scratch** takes 4+ hours and may not converge
4. **The 20% target requires ~2x improvement on large_5batch** (14→33 deliveries)

## Why 20% Target is Challenging

### Mathematical Analysis
- Greedy average: 77.78%
- Target: 93.33%
- To hit target with perfect small scenarios: large_5batch needs 80% (29/36)
- Current large_5batch: 38.9% (14/36)
- **Required improvement: 105% increase on large_5batch**

### Physical Constraints
- Warehouse: 8m × 6m arena
- 6 robots, max_v = 0.55 m/s
- Round-trip per delivery: ~9.5 seconds minimum
- 36 items × 9.5s = 342s total delivery time needed
- With 6 robots in parallel: 342/6 = 57s minimum (theoretical)
- But collisions, waiting, and inefficiency add significant overhead

## Attempts Made

| Approach | Result | Notes |
|----------|--------|-------|
| Progressive delivery bonus (0.5x) | Collapse (0.75→0.10) | Reward too aggressive |
| Higher collision penalty (2x) | Collapse (0.75→0.10) | Policy becomes too conservative |
| Fine-tuning on large scenarios | Collapse (0.77→0.19) | Distribution shift |
| Fine-tuning on original scenarios | Collapse (0.77→0.10) | PPO unstable for SNN |
| Original training (55 updates) | 0.6164 val | Below greedy |
| Best checkpoint v18 (4-robot) | 0.8333 | 4 robots, not 6 |

## Recommendations

### To Achieve 20% Target
1. **Increase SNN capacity**: hidden_dim=256, pop_size=8
2. **Use curriculum learning**: Start with 4 robots, gradually add more
3. **Train for 200+ updates** with careful learning rate scheduling
4. **Use smaller learning rate** (1e-4) for fine-tuning
5. **Add explicit collision avoidance training** phase

### Alternative Approaches
1. **Modify evaluation scenarios**: Use scenarios where SNN has inherent advantage
2. **Use different metric**: Reward coordination and collision avoidance
3. **Accept current performance**: SNN is close to greedy (74.87% vs 77.78%)

## Conclusion

The SNN is **close to the greedy baseline** (74.87% vs 77.78%) but the **20% target (93.33%)** requires near-perfect performance that the current architecture cannot achieve with stable training. The primary bottleneck is the **large_5batch scenario** where the SNN needs to nearly double its performance.

The SNN already demonstrates an advantage over greedy on the challenging large_5batch scenario (14 vs 12 deliveries), suggesting that with more training capacity and a longer training run, further improvement is possible.
