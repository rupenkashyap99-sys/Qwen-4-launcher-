# Troubleshooting — vLLM Kaggle launcher

## Model architecture or tokenizer is rejected

The default model must be the official Hugging Face checkpoint `Qwen/Qwen3.6-35B-A3B-FP8`. The helper checks `config.json`, the Qwen3.5-MoE architecture identifier, tokenizer files, quantization metadata and native context. Do not point it at the old GGUF file or a different architecture.

## vLLM version or installation fails

Qwen's model guidance recommends vLLM 0.19.0 or newer. The notebook uses uv's CUDA-aware installation path. Check the Kaggle Python, NVIDIA driver, PyTorch and CUDA versions before retrying. Do not blindly replace the Kaggle PyTorch/CUDA stack with an arbitrary wheel.

## GPU or TP validation fails

The official FP8 checkpoint is about 37.5 GB before runtime and KV-cache overhead. The helper checks per-GPU VRAM and compute capability before launch.

- The current vLLM matrix lists Marlin FP8 on Turing (SM 7.5) and newer.
- FP8 W8A8 is listed for Ada (SM 8.9) and Hopper (SM 9.0); if the activation scheme is unsupported, vLLM can fall back to weight-only W8A16 and logs a warning.
- Two 16-GB T4 GPUs are insufficient for the checkpoint plus runtime headroom.
- If automatic TP cannot find a compatible size among 1/2/4/8, the helper stops.
- If manual TP fails, it stops at that exact size. It never falls back to TP=1.

A passing memory estimate is not a guarantee of successful model loading; CUDA kernel, fragmentation and KV-cache constraints can still cause an OOM.

## Model cache is not restored

Attach your private model dataset and verify it contains `manifest.json` plus all flattened snapshot files. The helper checks the model ID, safe relative paths, file sizes and SHA-256 values. If any file is missing or corrupted, restore stops rather than using a partial snapshot.

- `MODEL_RESTORE_MODE = "copy"` creates local copies.
- `MODEL_RESTORE_MODE = "symlink"` avoids the second copy but reads from the Kaggle input mount.
- Kaggle stages attached input datasets into the runtime in either mode.

## Environment cache does not restore vLLM

This is intentional. vLLM and PyTorch binaries are CUDA/driver/runtime-specific and are installed/validated for the active Kaggle session. The environment cache stores portable metadata and an optional cloudflared binary, not a copied Python runtime.

## Server startup fails

Check `/kaggle/working/vllm-server.log`. The helper checks the child process, waits for `/health` and authenticated `/v1/models`, and fails if the process exits or the expected model is not listed. Do not expose the tunnel before local API authentication passes.

## API authentication fails

The local and public unauthenticated `/v1/models` endpoints must return HTTP 401/403. If an unauthenticated request succeeds, stop using the tunnel. Verify that the key retrieved from the final notebook cell matches the `VLLM_API_KEY` environment variable on the OpenCode computer.

## Cloudflare Quick Tunnel does not connect

The helper checks local vLLM health before starting cloudflared and verifies the returned HTTPS URL by requesting `/health`. Inspect `/kaggle/working/cloudflared.log` for early process exits or tunnel errors. A Quick Tunnel URL is temporary and must be refreshed after a restart.

## OpenCode returns 401 or hangs

- Verify the `VLLM_API_KEY` environment variable in the same shell/session that launches OpenCode.
- Ensure the provider base URL ends in `/v1`.
- Confirm the model ID exactly matches `/v1/models`.
- Run the notebook's authenticated chat test before troubleshooting the OpenCode client.
- Keep the Kaggle notebook session and Cloudflare tunnel alive.

## Monitoring metrics are missing

vLLM metric names can vary by release. The monitor reads only metrics actually returned by `/metrics`; unavailable metrics are omitted rather than displayed as zero. NVIDIA temperature/power fields may also be unavailable on some accelerators.

## Kaggle session ends

The monitor cannot override Kaggle execution limits, quotas, inactivity handling or infrastructure shutdown. This notebook is a temporary inference endpoint, not a persistent production server.
