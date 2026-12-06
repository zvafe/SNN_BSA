"""
snn_probe.py — Drop-In Real-Time SNN Hook Probe for PopSANActor / SymmetricPopSANActor.

Tailored specifically to the Option B PopSAN architecture:
  - Hooks standard __call__ modules (`encoder`, `fc_in`, `fc_out`) via PyTorch `register_forward_hook`.
  - Transparently instruments `lif1.forward_step` and `rec_lif2.forward_step` (which bypass
    `nn.Module.__call__` in PopSANActor.forward_step) and cleanly restores them on `detach()`.
  - Captures every LIF substep (`substeps=4` per env step): spikes (`spk1`, `spk2`),
    membrane potentials (`mem1`, `mem2`), firing-rate adaptation, decoder population readout,
    and a live weighted synaptic activity graph (`fc_in` -> `lif1` -> `rec_lif2` -> `fc_out`).

Quick usage in your notebook:
    from snn_probe import SNNProbe, run_probed_rollout

    run_probed_rollout(
        actor=actor,
        scenario=UNSEEN_VAL_SCENARIOS[0],
        env_cls=GPUWarehouseEnvOptionB,
        wrapper_cls=FixedOptionBEnvWrapper,
        device=device,
        agent_idx=0,
        steps=300,
        render_every=5,
    )
"""

from __future__ import annotations

from collections import deque, OrderedDict
import functools
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection


class SNNProbe:
    """
    Drop-in PyTorch Hook Probe for real-time PopSAN / RSNN visualization.

    Captures:
      1. Multi-layer spike raster across every LIF substep (`lif1`, `rec_lif2`).
      2. Membrane potential (V_m) + firing-rate adaptation traces for the top-K most active neurons.
      3. Firing-rate health histogram (dead / healthy / saturated) + motor population decoder bars.
      4. Live weighted synaptic activity graph (`encoder` -> `fc_in/lif1` -> `rec_lif2` -> `fc_out`).
    """

    def __init__(
        self,
        model: nn.Module,
        agent_idx: int = 0,
        window: int = 160,
        top_k_traces: int = 4,
        max_graph_nodes: int = 14,
        adapt_ema: float = 0.90,
    ):
        self.model = model
        self.agent_idx = agent_idx
        self.window = window
        self.top_k_traces = top_k_traces
        self.max_graph_nodes = max_graph_nodes
        self.adapt_ema = adapt_ema

        self._handles = []
        self._wrapped_methods = []  # list of (module, attr_name, original_fn)
        self.step_count = 0
        self.substep_count = 0

        # Rolling buffers (1 entry per substep for LIF layers, 1 entry per step for encoder/fc_out)
        self.spikes: OrderedDict[str, deque] = OrderedDict()
        self.membranes: OrderedDict[str, deque] = OrderedDict()
        self.adaptations: OrderedDict[str, deque] = OrderedDict()
        self.activations: OrderedDict[str, deque] = OrderedDict()
        self.weights: OrderedDict[str, np.ndarray] = OrderedDict()

        # Exponential moving average of firing rate per layer (for adaptation trace if layer has no explicit adapt state)
        self._ema_rate: dict[str, np.ndarray] = {}
        self.last_motor_probs: Optional[np.ndarray] = None  # [2, out_pop]
        self.last_action_norm: Optional[tuple[float, float]] = None

        self._fig = None
        self._axes = None

    # ------------------------------------------------------------------
    # Attach / Detach (Context Manager Safe)
    # ------------------------------------------------------------------
    def attach(self) -> "SNNProbe":
        self.detach()

        for name, mod in self.model.named_modules():
            if name == "":
                continue

            # 1) Capture synaptic weights for the live activity graph
            if isinstance(mod, nn.Linear):
                self.weights[name] = mod.weight.detach().float().cpu().numpy()
            else:
                # Capture recurrent or input weights inside RecLIFLayer / LIFLayer if exposed
                for w_attr in ("weight", "w_rec", "rec_weight", "fc_rec", "linear", "fc"):
                    if hasattr(mod, w_attr):
                        obj = getattr(mod, w_attr)
                        if isinstance(obj, nn.Linear):
                            self.weights[f"{name}.{w_attr}"] = obj.weight.detach().float().cpu().numpy()
                        elif torch.is_tensor(obj) and obj.ndim == 2:
                            self.weights[f"{name}.{w_attr}"] = obj.detach().float().cpu().numpy()

            # 2) Wrap custom `.forward_step(...)` on LIF / RecLIF layers
            #    (PopSANActor calls lif1.forward_step & rec_lif2.forward_step directly,
            #     bypassing PyTorch's nn.Module.__call__ forward hooks!)
            if hasattr(mod, "forward_step") and name in ("lif1", "rec_lif2") or (
                hasattr(mod, "forward_step")
                and any(k in mod.__class__.__name__.lower() for k in ("lif", "alif", "snn", "cell", "neuron"))
                and mod is not self.model
            ):
                self._wrap_forward_step(name, mod)
                continue

            # 3) Attach standard PyTorch forward hooks on leaf / encoder / linear projections
            if isinstance(mod, nn.Linear) or name in ("encoder", "fc_in", "fc_out"):
                h = mod.register_forward_hook(self._make_module_hook(name))
                self._handles.append(h)

        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

        for mod, attr_name, orig_fn in self._wrapped_methods:
            setattr(mod, attr_name, orig_fn)
        self._wrapped_methods.clear()

    def __enter__(self) -> "SNNProbe":
        return self.attach()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()

    # ------------------------------------------------------------------
    # Internal Recording Helpers
    # ------------------------------------------------------------------
    def _extract_agent_vec(self, t: torch.Tensor) -> Optional[np.ndarray]:
        if not torch.is_tensor(t) or t.ndim < 1:
            return None
        t_cpu = t.detach().float().cpu()
        if t_cpu.ndim == 1:
            return t_cpu.numpy()
        idx = min(self.agent_idx, t_cpu.shape[0] - 1)
        return t_cpu[idx].reshape(-1).numpy()

    def _push(self, store: OrderedDict, key: str, vec: np.ndarray) -> None:
        if key not in store:
            store[key] = deque(maxlen=self.window)
        store[key].append(vec)

    def _wrap_forward_step(self, layer_name: str, mod: nn.Module) -> None:
        orig_fn = mod.forward_step

        @functools.wraps(orig_fn)
        def wrapped(*args, **kwargs):
            out = orig_fn(*args, **kwargs)
            self._record_lif_output(layer_name, out)
            return out

        setattr(mod, "forward_step", wrapped)
        self._wrapped_methods.append((mod, "forward_step", orig_fn))

    def _record_lif_output(self, layer_name: str, out) -> None:
        """Record (spk, mem[, adapt]) emitted by LIFLayer.forward_step / RecLIFLayer.forward_step."""
        tensors = []
        if torch.is_tensor(out):
            tensors = [out]
        elif isinstance(out, (tuple, list)):
            tensors = [x for x in out if torch.is_tensor(x)]

        if not tensors:
            return

        spk_vec = self._extract_agent_vec(tensors[0])
        if spk_vec is not None:
            spk_bin = (spk_vec > 0.5).astype(np.float32)
            self._push(self.spikes, layer_name, spk_bin)

            # Update EMA firing-rate trace (shows firing-rate adaptation over time)
            if layer_name not in self._ema_rate or self._ema_rate[layer_name].shape != spk_bin.shape:
                self._ema_rate[layer_name] = spk_bin.copy()
            else:
                self._ema_rate[layer_name] = (
                    self.adapt_ema * self._ema_rate[layer_name] + (1.0 - self.adapt_ema) * spk_bin
                )

            # If the LIF layer emits an explicit 3rd adaptation tensor, record it;
            # otherwise record the EMA firing-rate adaptation envelope.
            if len(tensors) >= 3:
                ad_vec = self._extract_agent_vec(tensors[2])
                if ad_vec is not None:
                    self._push(self.adaptations, layer_name, ad_vec)
            else:
                self._push(self.adaptations, layer_name, self._ema_rate[layer_name].copy())

        if len(tensors) >= 2:
            mem_vec = self._extract_agent_vec(tensors[1])
            if mem_vec is not None:
                self._push(self.membranes, layer_name, mem_vec)

        self.substep_count += 1

    def _make_module_hook(self, layer_name: str):
        def hook(module, inp, out):
            if not torch.is_tensor(out):
                return
            vec = self._extract_agent_vec(out)
            if vec is None:
                return
            self._push(self.activations, layer_name, vec)

            # Decode motor population probabilities from fc_out [B, 2 * out_pop]
            if layer_name == "fc_out" and hasattr(self.model, "out_pop"):
                out_pop = int(self.model.out_pop)
                if vec.size == 2 * out_pop:
                    logits = torch.from_numpy(vec.reshape(2, out_pop))
                    probs = F.softmax(logits, dim=-1).numpy()
                    self.last_motor_probs = probs
                    if hasattr(self.model, "out_centers"):
                        centers = self.model.out_centers.detach().float().cpu().numpy()
                        decoded = (probs * centers[None, :]).sum(axis=-1)
                        self.last_action_norm = (float(decoded[0]), float(decoded[1]))

            # Periodically refresh weights during training
            if isinstance(module, nn.Linear) and self.step_count % 10 == 0:
                self.weights[layer_name] = module.weight.detach().float().cpu().numpy()

        return hook

    def mark_step(self) -> None:
        """Call once per environment step after the actor forward pass."""
        self.step_count += 1

    # ------------------------------------------------------------------
    # Live 4-Panel Dashboard
    # ------------------------------------------------------------------
    def _init_figure(self) -> None:
        plt.style.use("dark_background")
        self._fig, self._axes = plt.subplots(2, 2, figsize=(15.5, 9.2), dpi=110)
        self._fig.patch.set_facecolor("#0d1117")
        for ax in self._axes.flat:
            ax.set_facecolor("#161b22")
        self._fig.tight_layout(pad=2.4)

    def render(self, title_extra: str = "", in_notebook: bool = True, save_path: Optional[str] = None):
        """Redraw the 4-panel real-time SNN visualization."""
        if self._fig is None:
            self._init_figure()

        ax_raster, ax_trace, ax_health, ax_graph = self._axes.flat
        for ax in self._axes.flat:
            ax.clear()
            ax.set_facecolor("#161b22")

        palette = ["#58a6ff", "#3fb950", "#d29922", "#f778ba", "#a371f7"]

        # --------------------------------------------------------------
        # Panel 1 (Top-Left): Multi-Layer Spike Raster (per substep)
        # --------------------------------------------------------------
        y_offset = 0
        yticks, ylabels = [], []
        all_rates = []

        for idx, (lname, buf) in enumerate(self.spikes.items()):
            mat = np.stack(buf, axis=0)  # [T_sub, N]
            _, N = mat.shape
            stride = max(1, N // 64)
            sub = mat[:, ::stride]
            ts, ns = np.where(sub > 0.5)
            color = palette[idx % len(palette)]
            if ts.size > 0:
                ax_raster.scatter(ts, ns + y_offset, s=7, c=color, marker="|", linewidths=1.25)
            ax_raster.axhline(y_offset + sub.shape[1], color="#30363d", lw=0.8, ls="--")
            yticks.append(y_offset + sub.shape[1] / 2.0)
            ylabels.append(f"{lname}\n({N}n)")
            y_offset += sub.shape[1] + 3
            all_rates.append((lname, mat.mean(axis=0)))

        ax_raster.set_title(
            f"1. Live Spike Raster (Agent #{self.agent_idx} | Step {self.step_count}) {title_extra}",
            color="#f0f6fc", fontsize=10,
        )
        ax_raster.set_xlabel("Recent LIF Substeps (4 substeps / env step)")
        ax_raster.set_yticks(yticks)
        ax_raster.set_yticklabels(ylabels, fontsize=8.5)
        ax_raster.set_xlim(0, self.window)

        # --------------------------------------------------------------
        # Panel 2 (Top-Right): Membrane Potential V_m & Adaptation Envelope
        # --------------------------------------------------------------
        if self.membranes:
            # Prefer rec_lif2 (drives motor decoder), else first available
            mem_layer = "rec_lif2" if "rec_lif2" in self.membranes else list(self.membranes.keys())[-1]
            mem_mat = np.stack(self.membranes[mem_layer], axis=0)  # [T_sub, N]
            var_idx = np.argsort(mem_mat.var(axis=0))[-self.top_k_traces:][::-1]
            t_axis = np.arange(mem_mat.shape[0])

            for i, n_id in enumerate(var_idx):
                c = palette[i % len(palette)]
                ax_trace.plot(t_axis, mem_mat[:, n_id], color=c, lw=1.35, label=f"N{n_id} V_m")

                if mem_layer in self.adaptations and len(self.adaptations[mem_layer]) == len(self.membranes[mem_layer]):
                    ad_mat = np.stack(self.adaptations[mem_layer], axis=0)
                    if n_id < ad_mat.shape[1]:
                        ax_trace.plot(
                            t_axis, ad_mat[:, n_id], color=c, lw=1.0, ls="--", alpha=0.70, label=f"N{n_id} rate/adapt"
                        )

                if mem_layer in self.spikes and len(self.spikes[mem_layer]) == len(self.membranes[mem_layer]):
                    sp_mat = np.stack(self.spikes[mem_layer], axis=0)
                    if n_id < sp_mat.shape[1]:
                        sp_t = np.where(sp_mat[:, n_id] > 0.5)[0]
                        if sp_t.size > 0:
                            ax_trace.scatter(sp_t, mem_mat[sp_t, n_id], color="#ffffff", s=16, zorder=5)

            ax_trace.set_title(f"2. Membrane V_m (solid), Adaptation (dashed) & Spikes ({mem_layer})", color="#f0f6fc", fontsize=10)
            ax_trace.set_xlabel("Recent LIF Substeps")
            ax_trace.set_ylabel("Membrane Potential / Rate")
            ax_trace.legend(loc="upper right", fontsize=7, ncol=2)
            ax_trace.grid(True, color="#30363d", alpha=0.4)
        else:
            ax_trace.text(0.5, 0.5, "Waiting for LIF membrane states...", ha="center", va="center", color="#8b949e")
            ax_trace.set_title("2. Membrane V_m & Adaptation", color="#f0f6fc", fontsize=10)

        # --------------------------------------------------------------
        # Panel 3 (Bottom-Left): Firing-Rate Health + Decoder Readout
        # --------------------------------------------------------------
        if all_rates:
            flat_rates = np.concatenate([r for _, r in all_rates])
            dead_pct = 100.0 * np.mean(flat_rates < 0.01)
            sat_pct = 100.0 * np.mean(flat_rates > 0.80)
            healthy_pct = 100.0 - dead_pct - sat_pct

            bins = np.linspace(0.0, 1.0, 21)
            ax_health.hist(flat_rates, bins=bins, color="#58a6ff", edgecolor="#0d1117", alpha=0.85)
            ax_health.axvline(0.01, color="#f85149", ls="--", lw=1.2, label=f"Dead (<1%): {dead_pct:.1f}%")
            ax_health.axvline(0.80, color="#d29922", ls="--", lw=1.2, label=f"Saturated (>80%): {sat_pct:.1f}%")

            motor_str = ""
            if self.last_action_norm is not None:
                motor_str = f" | dec(u_v={self.last_action_norm[0]:+.2f}, u_w={self.last_action_norm[1]:+.2f})"
            ax_health.set_title(
                f"3. Firing-Rate Health (Healthy: {healthy_pct:.1f}% | Mean: {flat_rates.mean():.2f}){motor_str}",
                color="#f0f6fc", fontsize=10,
            )
            ax_health.set_xlabel("Mean Firing Rate (spikes / substep)")
            ax_health.set_ylabel("Neuron Count")
            ax_health.legend(loc="upper right", fontsize=8)
            ax_health.grid(True, color="#30363d", alpha=0.4)
        else:
            ax_health.text(0.5, 0.5, "Waiting for spike data...", ha="center", va="center", color="#8b949e")
            ax_health.set_title("3. Firing-Rate Health", color="#f0f6fc", fontsize=10)

        # --------------------------------------------------------------
        # Panel 4 (Bottom-Right): Live Weighted Synaptic Activity Graph
        # --------------------------------------------------------------
        self._draw_activity_graph(ax_graph)

        self._fig.tight_layout(pad=2.0)

        if save_path is not None:
            self._fig.savefig(save_path, dpi=130, facecolor=self._fig.get_facecolor())

        if in_notebook:
            try:
                from IPython.display import display, clear_output
                clear_output(wait=True)
                display(self._fig)
            except ImportError:
                plt.pause(0.001)
        else:
            plt.pause(0.001)

    def _get_recent_activity(self, key: str, target_len: int) -> np.ndarray:
        """Return a [0, 1] activity vector for a graph layer from spikes or activations."""
        if key in self.spikes and len(self.spikes[key]) > 0:
            arr = np.stack(list(self.spikes[key])[-12:], axis=0).mean(axis=0)
            return np.clip(arr, 0.0, 1.0)
        if key in self.activations and len(self.activations[key]) > 0:
            arr = np.abs(self.activations[key][-1])
            scale = np.percentile(arr, 95) + 1e-6
            return np.clip(arr / scale, 0.0, 1.0)
        return np.full(target_len, 0.35, dtype=np.float32)

    def _draw_activity_graph(self, ax) -> None:
        """
        Layered directed graph of PopSAN projections:
          encoder (192) --fc_in--> lif1 (128) --rec--> rec_lif2 (128) --fc_out--> motor_pop (16)
        Node size & color = live firing rate / activation.
        Edge color = Green (excitatory w > 0) / Red (inhibitory w < 0).
        """
        ax.set_title("4. Live Synaptic Activity Graph (Green=Excit, Red=Inhib)", color="#f0f6fc", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

        if "fc_in" not in self.weights or "fc_out" not in self.weights:
            ax.text(0.5, 0.5, "No fc_in / fc_out weights captured", ha="center", va="center", color="#8b949e")
            return

        W_in = self.weights["fc_in"]    # [hidden, obs*pop]
        W_out = self.weights["fc_out"]  # [2*out_pop, hidden]

        # Optional recurrent weight matrix inside rec_lif2
        rec_key = next((k for k in self.weights if "rec_lif2" in k), None)
        W_rec = self.weights[rec_key] if rec_key is not None else None

        # Define columns
        if W_rec is not None and W_rec.shape == (W_in.shape[0], W_in.shape[0]):
            col_specs = [
                ("encoder", W_in.shape[1], f"PopEnc\n({W_in.shape[1]})"),
                ("lif1", W_in.shape[0], f"LIF1\n({W_in.shape[0]})"),
                ("rec_lif2", W_out.shape[1], f"RecLIF2\n({W_out.shape[1]})"),
                ("fc_out", W_out.shape[0], f"OutPop\n({W_out.shape[0]})"),
            ]
            edge_mats = [W_in, W_rec, W_out]
        else:
            col_specs = [
                ("encoder", W_in.shape[1], f"PopEnc\n({W_in.shape[1]})"),
                ("lif1", W_in.shape[0], f"LIF1\n({W_in.shape[0]})"),
                ("rec_lif2", W_out.shape[1], f"RecLIF2\n({W_out.shape[1]})"),
                ("fc_out", W_out.shape[0], f"OutPop\n({W_out.shape[0]})"),
            ]
            edge_mats = [W_in, None, W_out]

        x_coords = np.linspace(0.08, 0.92, len(col_specs))
        layer_nodes = []
        for c_idx, (key, dim, label) in enumerate(col_specs):
            n_show = min(dim, self.max_graph_nodes)
            idx_arr = np.linspace(0, dim - 1, n_show, dtype=int)
            ys = np.linspace(0.14, 0.90, n_show)
            act_full = self._get_recent_activity(key, dim)
            act = act_full[np.clip(idx_arr, 0, len(act_full) - 1)]
            layer_nodes.append((x_coords[c_idx], ys, idx_arr, act, label))

        # Draw edges
        for l_idx, W in enumerate(edge_mats):
            x0, ys0, idx0, act0, _ = layer_nodes[l_idx]
            x1, ys1, idx1, act1, _ = layer_nodes[l_idx + 1]

            if W is None:
                # 1-to-1 / visual bridge when rec_lif2 weight isn't exposed as a 2D tensor
                segs = [[(x0, y0), (x1, y1)] for y0, y1 in zip(ys0, ys1)]
                colors = [(0.35, 0.65, 1.0, float(0.15 + 0.65 * a)) for a in act0]
                lc = LineCollection(segs, colors=colors, linewidths=1.1, zorder=1)
                ax.add_collection(lc)
                continue

            sub_W = W[np.ix_(idx1, idx0)]
            w_scale = np.percentile(np.abs(sub_W), 90) + 1e-6

            segs, colors, widths = [], [], []
            for j, y1 in enumerate(ys1):
                for i, y0 in enumerate(ys0):
                    val = sub_W[j, i] / w_scale
                    strength = abs(val) * (0.25 + 0.75 * act0[i])
                    if strength < 0.50:
                        continue
                    segs.append([(x0, y0), (x1, y1)])
                    alpha = float(np.clip(strength * 0.42, 0.08, 0.85))
                    colors.append((0.25, 0.85, 0.45, alpha) if val >= 0 else (0.95, 0.32, 0.32, alpha))
                    widths.append(float(np.clip(strength * 1.35, 0.4, 2.4)))

            if segs:
                lc = LineCollection(segs, colors=colors, linewidths=widths, zorder=1)
                ax.add_collection(lc)

        # Draw nodes on top
        for x, ys, _, act, label in layer_nodes:
            sizes = 38 + 145 * act
            ax.scatter(
                np.full_like(ys, x),
                ys,
                s=sizes,
                c=act,
                cmap="plasma",
                vmin=0.0,
                vmax=1.0,
                edgecolors="#f0f6fc",
                linewidths=0.75,
                zorder=3,
            )
            ax.text(x, 0.03, label, ha="center", va="bottom", color="#c9d1d9", fontsize=8.5)

        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)


@torch.no_grad()
def run_probed_rollout(
    actor: nn.Module,
    scenario,
    env_cls,
    wrapper_cls=None,
    device=None,
    num_robots: int = 6,
    max_time: float = 120.0,
    agent_idx: int = 0,
    steps: int = 300,
    render_every: int = 5,
    window: int = 160,
    in_notebook: bool = True,
):
    """
    One-line helper to run a live probed evaluation rollout inside your notebook.
    Works seamlessly with SymmetricPopSANActor + FixedOptionBEnvWrapper.
    """
    dev = device if device is not None else next(actor.parameters()).device
    base_env = env_cls(
        batch_size=1,
        scenarios=[scenario],
        num_robots=num_robots,
        max_time=max_time,
        device=str(dev),
    )
    env = wrapper_cls(base_env, enable_shaping=False) if wrapper_cls is not None else base_env
    local_obs, _ = env.reset()
    state = actor.init_state(num_robots, device=dev)
    actor.eval()

    use_sym = hasattr(actor, "act_norm") and hasattr(actor, "map_to_env_actions")

    with SNNProbe(actor, agent_idx=agent_idx, window=window) as probe:
        for step in range(steps):
            if use_sym:
                act_norm, _, state = actor.act_norm(local_obs.view(-1, 48), state, deterministic=True)
                v_cmd, w_cmd = actor.map_to_env_actions(act_norm, env.max_v, env.max_w)
            else:
                act, _, state = actor.act(local_obs.view(-1, 48), state, deterministic=True)
                v_cmd, w_cmd = act[:, 0], act[:, 1]

            local_obs, _, _, done, _ = env.step(v_cmd.view(1, num_robots), w_cmd.view(1, num_robots))
            probe.mark_step()

            if step % render_every == 0 or step == steps - 1 or bool(done.all().item()):
                v0 = float(v_cmd[agent_idx].item())
                w0 = float(w_cmd[agent_idx].item())
                probe.render(title_extra=f"| v={v0:.2f}, w={w0:+.2f}", in_notebook=in_notebook)

            if bool(done.all().item()):
                break

    return env.get_metrics()
