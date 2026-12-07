# Qwen4-35B-A3B on Kaggle with Ollama

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/rupenkashyap99-sys/Qwen-4-launcher-/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb)

**Import the notebook manually in Kaggle:** Copy the GitHub notebook URL below, then open Kaggle → New Notebook → File → Import Notebook → Link and paste it there.

```text
https://github.com/rupenkashyap99-sys/Qwen-4-launcher-/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb
```
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Kaggle%20GPU-20BEFF)
![Engine](https://img.shields.io/badge/engine-Ollama-111111)

This branch migrates the existing Kaggle launcher from vLLM to the official Ollama runtime. The original notebook path, original notebook structure plus two dashboard cells, helper module path, and Kaggle workflow are retained. Ollama is installed and started inside the existing helper module; no new notebook cells are introduced.

## Configuration

Launcher package version: `0.4.0`.

| Item | Value |
|---|---|
| Source model | `qwen4:35b-a3b-q4_K_M` |
| Ollama model size | approximately 37 GB |
| Checkpoint format / quantization | GGUF / Q4_K_M |
| Published native context | 1M |
| Served model ID | `qwen4:35b-a3b-q4_K_M` |
| Requested context | 262,144 (`num_ctx`) |
| Ollama API | Loopback only: `127.0.0.1:11434` |
| Authenticated gateway | `127.0.0.1:8000` |
| Public API | Cloudflare Quick Tunnel → gateway only |
| Client | OpenCode Desktop |

The exact tag is available in the [Ollama Qwen4 library](https://ollama.com/library/qwen4). The Q4_K_M package is approximately 37 GB. Qwen4 has a native 1M-token context window; this launcher deliberately configures 256K (262,144 tokens) to stay within the existing Kaggle memory budget.

## Important dual-T4 limitation

An approximately 37 GB model can potentially be distributed across two 16 GB T4 GPUs, but the remaining VRAM must also accommodate the Ollama runtime and KV cache. **A 256K context on dual T4 is not guaranteed.** The notebook does not claim success from GPU visibility or aggregate VRAM. After real inference it checks that Ollama runner processes have memory allocations on both GPUs; a missing allocation is reported as unverified/failure. If loading or 256K inference runs out of memory, the notebook stops rather than silently changing the model or context.

Ollama automatically places layers across available GPUs; the old vLLM tensor-parallel setting is not used as an Ollama control.

## What the existing notebook does

1. Loads Kaggle credentials from Secrets without printing them.
2. Clones this migration branch and imports the active `scripts/ollama_kaggle.py` helper.
3. Restores a private Ollama model store (`manifests/` and `blobs/`) after SHA-256 validation, or pulls the exact source tag.
4. Installs the official Ollama runtime without replacing Kaggle's PyTorch/CUDA stack.
5. Uses the pinned Qwen4 model tag and applies the configured 256K context through the existing Ollama helper.
6. Starts Ollama on loopback and starts the authenticated OpenAI-compatible gateway.
7. Rejects unauthenticated `/v1/*` requests at the gateway and strips Authorization before proxying to Ollama.
8. Exposes only the gateway through Cloudflare Quick Tunnel (HTTP/2, IPv4).
9. Verifies public authenticated inference and actual per-GPU Ollama runner allocations.
10. Starts the separate AI Control Center dashboard service without changing the Ollama engine.
11. Optionally uploads separate private model-store and runtime datasets.
12. Prints an OpenCode provider configuration and provides a deliberate API-key retrieval cell.

## Kaggle setup

- Enable Internet and choose a dual NVIDIA T4 GPU accelerator.
- Add Kaggle Secret `KAGGLE_API_TOKEN` and enable notebook access.
- Set `KAGGLE_USERNAME` in the configuration cell.
- Keep `I_CONFIRM_MODEL_LICENSE_AND_PRIVATE_STORAGE = False` unless private caching is permitted by the model terms.
- Run all 20 notebook cells in order. The dashboard build cell requires Node.js and npm. The optional monitoring cell can be skipped.
- The notebook clones this repository's `qwen4-35b-a3b-q4km` branch so its helper code and model configuration stay in sync.

## Ionex Control Center dashboard

The browser dashboard now uses a dedicated React + Vite frontend with a Strata-inspired information architecture and visual system: a clean light workspace, compact left navigation, restrained green accent, neutral surfaces, metric cards, charts, and responsive layouts across Monitor, Models, Configuration, AI Chat and Usage. The old embedded HTML page has been removed. The frontend is built in the Kaggle notebook, then served by the existing FastAPI dashboard API on loopback port 8081 through its own Cloudflare Quick Tunnel.

The UI is adapted for Ionex and the Ollama API; Strata's desktop-only React components are not imported directly because they depend on Strata's native host, runtime store and engine-specific telemetry contract. The visual structure and monitoring concepts are based on Strata's MIT-licensed project. The Ollama daemon, model cache, authenticated OpenCode gateway and engine configuration remain unchanged.

### Feature coverage compared with Strata

- **Monitor:** GPU load/VRAM/temperature/power, CPU/RAM/disk, disk read/write throughput, generation and prompt-processing speed history, context used for the latest request, running Ollama model instances, persistent recent-request history, and export/print.
- **Models:** installed model family/parameter/quantization metadata, model pull progress, load/unload/delete, keep-alive selection, multiple running instances, live VRAM usage and model capability detection.
- **Configuration:** context, temperature, top-p/top-k/min-p, repetition/presence/frequency penalties, seed, output limit, batch size, GPU layer count, CPU threads, validated JSON for supported Ollama options, plus read-only runtime information.
- **Image reading:** image upload is enabled only when the selected model reports vision capability.
- **Usage:** SQLite-backed session/message/token totals, active days, peak hour, favorite model, model-wise token totals, daily activity heatmap, all-time/30-day/7-day filters and recent request history.

**Ollama runtime limitations (not presented as working controls):** Strata's per-GPU Main/Helper/Off assignment, model split and fit estimator, low-RAM profile, expert/KV-cache occupancy and cache-precision controls, Strata engine flags, MCP server lifecycle/tools execution, and exact active/queued request counters are not exposed by the standard Ollama API. Ionex reports the relevant limitations rather than pretending these settings are active. The Expert Settings panel includes an MTP request toggle that sends `draft_num_predict: 4` when ON and `0` when OFF. Actual speculative/MTP activation remains dependent on the installed Ollama runtime and model; the standard API does not confirm whether draft tokens were accepted, so the dashboard labels this as a requested setting rather than verified runtime state. Usage history is stored in the Kaggle runtime's local SQLite file and is lost if that runtime storage is deleted.

Open the separate dashboard HTTPS URL printed by the notebook and enter the private API key. The dashboard URL is temporary and should be kept private. The Kaggle environment must provide Node.js and npm to build the frontend.

## Existing OpenCode gateway

The existing OpenCode tunnel continues to expose only the authenticated OpenAI-compatible gateway. Use its URL ending in `/v1` for OpenCode; use the separate dashboard URL for browser-based control.

## OpenCode

The generated provider uses the authenticated gateway URL ending in `/v1` and the environment variable `OLLAMA_API_KEY`. Merge the generated provider into your existing OpenCode config without deleting other providers.

```bash
opencode models
opencode run --model ollama-kaggle/qwen4:35b-a3b-q4_K_M "Reply exactly: OpenCode to Kaggle Ollama connection verified."
```

The desktop command is a separate end-to-end check; a Kaggle-side inference test does not prove that OpenCode has loaded the configuration.

## Private Kaggle datasets

- `ollama-model-qwen4-35b-a3b-q4-k-m`: native Ollama manifests/blobs plus relative paths, sizes and SHA-256 hashes.
- `ollama-environment-cache`: portable Python/PyTorch/CUDA/GPU metadata and optional cloudflared binary. Ollama is installed for each session.

Keep both datasets private. Old Hugging Face/vLLM caches are not treated as Ollama caches.

## Security

- Ollama listens on loopback and is never the Cloudflare tunnel origin.
- The gateway checks the bearer key for every allowed `/v1/*` request and removes the Authorization header before forwarding.
- The dashboard requires a short-lived session token; its chat request keeps the API key server-side.
- Keep the API key, tunnel URL, Kaggle token and private datasets confidential.
- Kaggle sessions and Quick Tunnel URLs are temporary.

## Development checks

```bash
python -m compileall -q scripts tests
python -m pytest -q
```

Automated tests validate source structure and local logic; they do not replace a live Kaggle dual-T4 integration test. The actual model pull, 256K inference, runner placement, Cloudflare reachability and OpenCode desktop connection remain runtime checks.

## Dashboard source and attribution

The dashboard layout is informed by the Strata project, especially `NativeMonitor.tsx`, `NativeModels.tsx`, `NativeSettings.tsx` and `UsageDashboard.tsx` in [Niko1221/Strata](https://github.com/Niko1221/Strata). Strata is MIT-licensed. Ionex uses an adapted React frontend rather than directly importing components that require Strata's desktop-native host.

## References

- [Ollama Qwen4 35B-A3B](https://ollama.com/library/qwen4)
- [Ollama API documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [OpenCode provider configuration](https://opencode.ai/docs/providers)

## License

Original repository code and documentation are licensed under [MIT](LICENSE). Model weights and third-party components retain their own licenses and terms.
