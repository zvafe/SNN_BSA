# Workspace Agent Rules

- **Local Inference Server Safety:** The local LLM powering this interface runs as `llama-server` on port 8080 and utilizes the RTX 5060 Ti GPU.
- **DO NOT terminate `llama-server`:** Never execute `kill` or `pkill` on `llama-server` or any process ID found via `nvidia-smi` without explicit user permission, as doing so immediately terminates your own inference session.
