# SNN_BSA — Spiking Neural Network Orchestrator for Factory AMR Fleets

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/zvafe/SNN_BSA/blob/main/v0.5/colab_demo_v05.ipynb)

Research workspace exploring spiking neural networks (SNNs) as the centralized task-allocation
layer for a small fleet of autonomous mobile robots (AMRs) feeding a tobacco primary-processing line.

> **Interactive Browser Demo (No Local Setup):** Click **Open in Colab** above to run `v0.5/colab_demo_v05.ipynb` on any computer — includes live HTML5 factory animations, side-by-side Greedy vs. CT-SGNN comparison, interactive `SGNNProbe` spike/membrane X-Ray, and ONNX latency benchmarking.

## Evolution

| Version | Focus | Outcome |
|---|---|---|
| **v0.1** | *Option A*: single SNN policy trained against a greedy baseline in a 2D sim (`snn_option_a*.ipynb`). | Proof of concept; SNN learned basic delivery but did not beat greedy reliably. |
| **v0.2** | *Option B*: multi-agent PPO (MAPPO) with SNN actors (`option_b_mappo_fixed*.ipynb`). | Better coordination, but training was unstable. |
| **v0.3** | Diagnosis & evaluation of v0.2 — reward probes, warm-up, coordination scenarios (`DIAGNOSIS.md`, `EVALUATION_SUMMARY.md`). | Identified root causes: SNN doing low-level motor control (circling), LIF membrane collapse under RL, reward fragility. |
| **v0.4** | Pivot: **snnTorch Spiking GNN (SGNN)** as a high-level orchestrator; motion handled by Hungarian assignment + A* (`BLUEPRINT.md`, `train_sgnn.py`). | Stable training; SNN now assigns tasks instead of steering wheels. |
| **v0.5** | **CT-SGNN** (continuous-time spiking GNN with persistent LIF membranes) on a realistic JTI factory layout with two-wave coupled batches; paper draft in `paper/`. | Current version. |

## Download only v0.5

Using git sparse checkout (only fetches what's needed):

```bash
git clone --filter=blob:none --sparse https://github.com/zvafe/SNN_BSA.git
cd SNN_BSA
git sparse-checkout set v0.5
```

Or without git, using the GitHub tarball:

```bash
curl -L https://github.com/zvafe/SNN_BSA/archive/refs/heads/main.tar.gz \
  | tar -xz --strip-components=1 SNN_BSA-main/v0.5
```
