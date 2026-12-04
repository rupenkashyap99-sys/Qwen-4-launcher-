# Qwen3.6-35B-A3B FP8 on Kaggle with vLLM

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/rupenkashyap99-sys/Vllm-qwen-launcher/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Kaggle%20GPU-20BEFF)
![Engine](https://img.shields.io/badge/engine-vLLM-blue)

This repository preserves the existing Kaggle notebook and Python helper layout while replacing the previous inference runtime with the **real vLLM serving engine**. It downloads the official Hugging Face Qwen3.6 FP8 checkpoint, validates GPU and tensor-parallel compatibility, launches an authenticated OpenAI-compatible API, and optionally exposes it through a temporary Cloudflare Quick Tunnel.

## Repository details

| Item | Details |
|---|---|
| Repository | `rupenkashyap99-sys/Vllm-qwen-launcher` |
| Notebook | `notebooks/Strata_Kaggle_Launcher.ipynb` (original path and 21 cells preserved) |
| Helper | `scripts/strata_kaggle.py` (original module path preserved) |
| Model | `Qwen/Qwen3.6-35B-A3B-FP8` |
| Checkpoint format | Hugging Face Transformers / safetensors |
| Checkpoint size | Approximately 37.5 GB |
| Engine | vLLM >= 0.19.0 |
| Context | 65,536 tokens in the notebook; native model context is 262,144 |
| API | Authenticated OpenAI-compatible `/v1` |
| Tunnel | Temporary Cloudflare Quick Tunnel |
| Client | OpenCode Desktop |

## Open the notebook in Kaggle

[**Import this repository's notebook into Kaggle →**](https://kaggle.com/kernels/welcome?src=https://github.com/rupenkashyap99-sys/Vllm-qwen-launcher/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb)

If the import page does not open automatically, choose **New Notebook → Load from URL** and paste:

```text
https://github.com/rupenkashyap99-sys/Vllm-qwen-launcher/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb
```

The imported notebook is a copy. Kaggle Secrets and private datasets must be attached/configured separately.

## Model and hardware compatibility

The default checkpoint is the official `Qwen/Qwen3.6-35B-A3B-FP8` Hugging Face repository. Its model configuration declares the `qwen3_5_moe` architecture and FP8 quantization. The model's published vLLM guidance recommends vLLM 0.19.0 or newer.

- The previous `UD-Q4_K_XL` GGUF is **not** loaded by this vLLM workflow.
- The checkpoint's native context is 262,144 tokens; this notebook requests 65,536.
- vLLM's current quantization matrix lists Marlin FP8 on Turing and newer, while FP8 W8A8 is listed for Ada/Hopper-class GPUs. When the requested activation scheme is unavailable, vLLM can fall back to weight-only W8A16 and logs a warning; this is not the same execution scheme as native FP8 W8A8.
- The helper checks compute capability, visible GPU count, currently free per-GPU VRAM, selected TP size and estimated weight/runtime headroom. Auto TP searches GPU combinations and chooses a balanced compatible group instead of assuming the first devices are best.
- The official FP8 checkpoint is about 37.5 GB before runtime and KV-cache overhead. Two 16-GB T4 GPUs do not have enough aggregate VRAM for this checkpoint. A larger compatible accelerator configuration is required.
- Auto TP chooses a compatible value among 1, 2, 4 and 8. Manual TP failures stop the launch; there is no silent fallback.

These checks are conservative planning checks, not a substitute for actual Kaggle inference. Model loading can still fail because of CUDA, driver, kernel, runtime-memory or platform constraints.

## What the notebook does

1. Loads Kaggle credentials from the Kaggle Secrets store without printing them.
2. Clones/updates this repository and imports the existing helper module.
3. Restores a private Hugging Face snapshot cache when attached, or downloads the official checkpoint.
4. Installs and verifies vLLM >= 0.19.0 using the active CUDA/PyTorch environment.
5. Validates checkpoint architecture, tokenizer, quantization and 65,536-token context.
6. Detects GPUs and validates tensor parallelism and VRAM before launch.
7. Starts the official `vllm serve` command with API-key authentication.
8. Waits for model loading, checks local API authentication, and only then starts Cloudflare.
9. Verifies unauthenticated rejection, authenticated model listing and a real chat completion.
10. Checks GPU allocations after inference and optionally monitors Prometheus/NVIDIA metrics.
11. Optionally uploads the model snapshot and environment metadata to separate private Kaggle Datasets.
12. Prints an OpenCode-compatible provider configuration and provides a deliberate API-key retrieval cell.

## Kaggle setup

### 1. Configure the notebook

- Enable **Internet**.
- Select an NVIDIA GPU accelerator.
- Add a Kaggle Secret named `KAGGLE_API_TOKEN` and enable notebook access.
- Edit `KAGGLE_USERNAME` in the configuration cell.
- Leave `API_KEY = None` to generate a random key; do not put a key into notebook source.
- Keep `I_CONFIRM_MODEL_LICENSE_AND_PRIVATE_STORAGE = False` unless you have reviewed and accepted the model terms for a private copy.

### 2. Run the notebook checks

Run the setup, launch, API-verification, cache and OpenCode-configuration cells in order. The six-hour monitoring cell is optional—skip it until after the endpoint is in use, otherwise it will keep the notebook busy. Review the launch plan before starting vLLM. Wait for local health, API authentication, public tunnel, authenticated generation and GPU-allocation checks to pass before connecting OpenCode. Quick Tunnel startup explicitly uses HTTP/2 over IPv4 to avoid relying on QUIC/UDP egress; failure output includes recent cloudflared logs. This cannot bypass Kaggle Internet or egress restrictions.

### 3. Open the protected web dashboard and chat

When the existing **start** cell prints the temporary HTTPS endpoint, open the root URL (the URL without `/v1`) in your browser. It now serves the vLLM Control Center with GPU/VRAM/utilization/temperature, model/API health, cumulative token/request metrics, live aggregate output throughput (tokens/sec), plus a multi-turn chat interface. The live throughput is calculated from real Prometheus generation-token counter changes between authenticated dashboard refreshes; the first sample displays “Sampling…” and counter resets are not reported as a fabricated speed.

- Run the final **Retrieve the vLLM API key** notebook cell and copy the key privately.
- Enter that key in the dashboard sign-in screen. A wrong key is rejected; successful login creates a short-lived in-memory dashboard session.
- The browser does not save or send the raw API key with chat requests. The server verifies the key and proxies chat using its private local copy.
- Dashboard status and chat APIs require the dashboard session. The raw vLLM `/metrics` endpoint remains blocked from the public tunnel.
- Keep the Kaggle session running. The dashboard and temporary Quick Tunnel stop when Kaggle ends the runtime.

The notebook itself remains the same 21 cells with the same IDs and order; dashboard startup is integrated into the existing helper call used by the current start cell.

### 4. Verify OpenCode from your desktop

After setting `VLLM_API_KEY` in the same shell/session that launches OpenCode and merging the generated provider object into your existing config, run:

```bash
opencode models
opencode run --model vllm-kaggle/qwen3-6-35b-a3b-fp8 "Reply exactly: OpenCode to Kaggle vLLM connection verified."
```

The first command must list vllm-kaggle/qwen3-6-35b-a3b-fp8; the second must return the requested response. This is a separate desktop-client test and is not proven by the Kaggle-side API smoke test alone. See [OpenCode setup](docs/opencode-setup.md).

### 5. Private cache datasets

The notebook stores two separate datasets:

- `vllm-model-qwen36-35b-a3b-fp8` — flattened Hugging Face snapshot files plus a path/size/SHA-256 manifest. Upload requires the explicit model-license confirmation.
- `vllm-environment-cache` — Python/PyTorch/CUDA/vLLM/GPU metadata and an optional portable cloudflared binary. GPU-specific vLLM Python binaries are deliberately rebuilt for each runtime.

Keep both datasets private. The uploader does not request public visibility. Kaggle may need time to process each dataset after upload.

### 6. Connect OpenCode

After the public authenticated chat test succeeds:

1. Merge the generated root `model` selection and `providers.vllm-kaggle` entry into your existing OpenCode config (preserve unrelated providers and settings). The generated config uses OpenCode's current custom-provider schema and a stable model alias.
2. Set `VLLM_API_KEY` on the computer running OpenCode to the key retrieved in the final notebook cell.
3. Use the printed `https://…trycloudflare.com/v1` base URL.
4. Keep the Kaggle runtime and tunnel alive while using the endpoint.

The Quick Tunnel URL changes when its process/session restarts. Update the OpenCode base URL when that happens.

## Security

- Kaggle credentials are read from Secrets and written to a temporary file with restricted permissions.
- The vLLM API key is generated randomly when not supplied and stored in a temporary owner-only file.
- The key is not printed by normal logs or included in the repository.
- vLLM API authentication is checked locally before starting the public tunnel.
- The public endpoint must reject unauthenticated `/v1/models` requests with HTTP 401/403.
- Keep the API key, Cloudflare URL, Kaggle token and private model datasets confidential.
- Stop the server/tunnel when finished. Kaggle notebooks are not permanent hosting infrastructure.

## Project files

- `notebooks/Strata_Kaggle_Launcher.ipynb` — original 21-cell Kaggle notebook, migrated in place.
- `scripts/strata_kaggle.py` — original helper module path, migrated to vLLM.
- `tests/test_strata_kaggle.py` — unit tests for vLLM helpers.
- `docs/kaggle-setup.md` — setup and cache workflow.
- `docs/opencode-setup.md` — OpenCode provider setup.
- `docs/troubleshooting.md` — model, GPU, API and tunnel troubleshooting.

## Development checks

```bash
python -m compileall -q scripts tests
python -m pytest -q
```

Unit tests do not replace a real Kaggle GPU integration test. The repository CI can validate Python logic and notebook structure, but actual model loading, TP participation, Cloudflare connectivity and generation must be run in a Kaggle GPU session.

## References

- [Official Qwen3.6-35B-A3B model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
- [Official Qwen3.6-35B-A3B-FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8)
- [vLLM FP8 hardware support](https://docs.vllm.ai/en/latest/features/quantization/fp8/)
- [OpenCode provider configuration](https://opencode.ai/docs/providers)

## License

Original repository code and documentation are licensed under [MIT](LICENSE). Model weights and third-party components retain their own licenses and terms.
