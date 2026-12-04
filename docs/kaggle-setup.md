# Kaggle setup — vLLM Qwen3.6 launcher

The **Open in Kaggle** badge in the [repository README](../README.md) imports the existing notebook. It does not grant access to private datasets or Secrets.

## First run

- [ ] Import `notebooks/Strata_Kaggle_Launcher.ipynb` from this repository.
- [ ] Enable Internet and select a compatible NVIDIA GPU accelerator.
- [ ] Add a Kaggle Secret named `KAGGLE_API_TOKEN` and enable notebook access.
- [ ] Set `KAGGLE_USERNAME` in the configuration cell.
- [ ] Keep the default official checkpoint `Qwen/Qwen3.6-35B-A3B-FP8` unless you intentionally change both model ID and compatibility settings.
- [ ] Review the model license. Keep `I_CONFIRM_MODEL_LICENSE_AND_PRIVATE_STORAGE = False` until private model caching is permitted.
- [ ] Run the notebook from top to bottom and review the GPU/TP launch plan.
- [ ] Confirm local health and API-key authentication before exposing the server through Cloudflare.
- [ ] Confirm the public endpoint rejects unauthenticated requests and a real authenticated chat completion succeeds.

## Hardware and TP validation

The FP8 checkpoint is approximately 37.5 GB before vLLM runtime and KV-cache memory. The helper checks the selected GPU count, compute capability and per-GPU VRAM. It supports TP sizes 1, 2, 4 and 8 where the hardware and memory check pass.

- Automatic mode selects a compatible TP size from the visible GPUs.
- Manual mode uses the exact requested TP size.
- If manual TP=2/4/8 cannot fit or the GPU count is insufficient, the helper stops with an error.
- The helper does not silently downgrade TP, switch quantization or substitute a different model.

The current vLLM matrix lists Marlin FP8 on Turing and newer, while FP8 W8A8 is listed for Ada/Hopper-class GPUs. If the activation scheme is unsupported, vLLM can fall back to weight-only W8A16 and logs a warning. That fallback is not the same as native FP8 W8A8. Kernel availability still depends on the exact vLLM/CUDA build. Two 16-GB T4 GPUs do not provide enough aggregate VRAM for the 37.5-GB checkpoint plus runtime overhead.

## Returning sessions: restore caches

- [ ] Attach your private model cache and environment cache using **Add Input**.
- [ ] Keep the model ID and dataset slug consistent with the configuration.
- [ ] Run the notebook in order.
- [ ] Confirm the model-cache manifest, file sizes and SHA-256 checks.
- [ ] Confirm the checkpoint architecture/tokenizer and vLLM version checks pass.
- [ ] Confirm the TP plan and authenticated API checks pass.

Model cache restore supports `copy` and `symlink` modes. Kaggle still stages the attached dataset into the session either way; symlink mode only avoids the second local copy.

## Private cache upload

Two separate datasets are used:

- `vllm-model-qwen36-35b-a3b-fp8`: Hugging Face model snapshot plus manifest. Upload requires the explicit license confirmation.
- `vllm-environment-cache`: Python, PyTorch, CUDA, vLLM, GPU and cloudflared metadata. The environment cache does not store a GPU-specific vLLM installation archive.

The uploader does not request public visibility. Verify that the datasets remain private in Kaggle.

## Session monitoring

The optional monitor samples local vLLM health, the Prometheus metrics endpoint and NVIDIA GPU state. It does not bypass Kaggle execution limits, GPU quotas, inactivity behavior or infrastructure shutdown.
