# Project Rules (`snn_project`)

## CRITICAL: Do Not Kill `llama-server`
- `llama-server` (port `8080`) is the local LLM server powering this OpenCode session.
- **NEVER** kill `llama-server` or any PID listed by `nvidia-smi` to free VRAM.
- Work within the remaining ~2.5 GB VRAM by reducing `B_TRAIN` (e.g. `8` or `16`), using `torch.no_grad()` during evaluation, calling `torch.cuda.empty_cache()`, or running lightweight checks on CPU.
