# Qwen3.6-35B-A3B Coding on Kaggle with Ollama

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/rupenkashyap99-sys/Vllm-qwen-launcher/blob/ollama-qwen35b-64k-migration/notebooks/Strata_Kaggle_Launcher.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Kaggle%20GPU-20BEFF)
![Engine](https://img.shields.io/badge/engine-Ollama-111111)

This branch migrates the existing Kaggle launcher from vLLM to the official Ollama runtime. The original notebook path, **21-cell count, cell IDs/order/types**, helper module path, and Kaggle workflow are retained. Ollama is installed and started inside the existing helper module; no new notebook cells are introduced.

## Configuration

| Item | Value |
|---|---|
| Source model | `qwen3.6:35b-a3b-coding` |
| Ollama model size | 23–24 GB |
| Checkpoint format / quantization | GGUF / Q4_K_M |
| Published native context | 256K |
| Served alias | `qwen3.6-35b-coding-64k` |
| Requested context | 65,536 (`num_ctx`) |
| Ollama API | Loopback only: `127.0.0.1:11434` |
| Authenticated gateway | `127.0.0.1:8000` |
| Public API | Cloudflare Quick Tunnel → gateway only |
| Client | OpenCode Desktop |

The exact model tag is listed in the [Ollama library](https://ollama.com/library/qwen3.6%3A35b-a3b-coding). The published package is approximately 23–24 GB, uses the Q4_K_M GGUF quantization, and reports a 256K context window. Before serving, the helper checks the exact tag, GGUF format, Qwen MoE architecture, tokenizer metadata, chat template and quantization; it then sets 65,536 context explicitly in a Modelfile and verifies the resulting Ollama model metadata. <https://ollama.com/library/qwen3.6%3A35b-a3b-coding>

## Important dual-T4 limitation

A 23–24 GB model can potentially be distributed across two 16 GB T4 GPUs, but the remaining VRAM must also accommodate the Ollama runtime and KV cache. **A 64K context on dual T4 is not guaranteed.** The notebook does not claim success from GPU visibility or aggregate VRAM. After real inference it checks that Ollama runner processes have memory allocations on both GPUs; a missing allocation is reported as unverified/failure. If loading or 64K inference runs out of memory, the notebook stops rather than silently changing the model or context.

Ollama automatically places layers across available GPUs; the old vLLM tensor-parallel setting is not used as an Ollama control.

## What the existing notebook does

1. Loads Kaggle credentials from Secrets without printing them.
2. Clones this migration branch and imports the existing `scripts/strata_kaggle.py` helper.
3. Restores a private Ollama model store (`manifests/` and `blobs/`) after SHA-256 validation, or pulls the exact source tag.
4. Installs the official Ollama runtime without replacing Kaggle's PyTorch/CUDA stack.
5. Creates the 64K model alias and checks `/api/show` for `num_ctx 65536`.
6. Starts Ollama on loopback and starts the authenticated OpenAI-compatible gateway.
7. Rejects unauthenticated `/v1/*` requests at the gateway and strips Authorization before proxying to Ollama.
8. Exposes only the gateway through Cloudflare Quick Tunnel (HTTP/2, IPv4).
9. Verifies public authenticated inference and actual per-GPU Ollama runner allocations.
10. Preserves the dashboard login, multi-turn chat, GPU telemetry and measured token/s display.
11. Optionally uploads separate private model-store and runtime datasets.
12. Prints an OpenCode provider configuration and provides a deliberate API-key retrieval cell.

## Kaggle setup

- Enable Internet and choose a dual NVIDIA T4 GPU accelerator.
- Add Kaggle Secret `KAGGLE_API_TOKEN` and enable notebook access.
- Set `KAGGLE_USERNAME` in the configuration cell.
- Keep `I_CONFIRM_MODEL_LICENSE_AND_PRIVATE_STORAGE = False` unless private caching is permitted by the model terms.
- Run the existing 21 cells in order. The optional monitoring cell can be skipped.
- The notebook currently pins its helper clone to `ollama-qwen35b-64k-migration`. After merging this branch into `main`, update `REPO_BRANCH` in the notebook to `main`.

## Dashboard and token/s

Open the temporary HTTPS URL printed by the start cell (without `/v1`). Enter the private key from the final cell to unlock the dashboard. Dashboard chat sends requests directly to the loopback Ollama `/api/chat` endpoint; Ollama's actual `eval_count` and `eval_duration` fields are used to calculate output tokens/sec. Before a measured chat response exists, token/s is shown as unavailable rather than fabricated. GPU temperature, VRAM and utilization come from `nvidia-smi`.

## OpenCode

The generated provider uses the authenticated gateway URL ending in `/v1` and the environment variable `OLLAMA_API_KEY`. Merge the generated provider into your existing OpenCode config without deleting other providers.

```bash
opencode models
opencode run --model ollama-kaggle/qwen3.6-35b-coding-64k "Reply exactly: OpenCode to Kaggle Ollama connection verified."
```

The desktop command is a separate end-to-end check; a Kaggle-side inference test does not prove that OpenCode has loaded the configuration.

## Private Kaggle datasets

- `ollama-model-qwen36-35b-a3b-coding`: native Ollama manifests/blobs plus relative paths, sizes and SHA-256 hashes.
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

Automated tests validate source structure and local logic; they do not replace a live Kaggle dual-T4 integration test. The actual model pull, 64K inference, runner placement, Cloudflare reachability and OpenCode desktop connection remain runtime checks.

## References

- [Ollama Qwen3.6 35B-A3B Coding](https://ollama.com/library/qwen3.6%3A35b-a3b-coding)
- [Ollama API documentation](https://github.com/ollama/ollama/blob/main/docs/api.md)
- [OpenCode provider configuration](https://opencode.ai/docs/providers)

## License

Original repository code and documentation are licensed under [MIT](LICENSE). Model weights and third-party components retain their own licenses and terms.
