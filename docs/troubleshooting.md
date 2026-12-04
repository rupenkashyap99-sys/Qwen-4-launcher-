# Troubleshooting — Ollama Kaggle launcher

## Exact model tag cannot be pulled

The notebook intentionally pulls `qwen3.6:35b-a3b-coding`. Check Kaggle Internet access and the current [Ollama library tag](https://ollama.com/library/qwen3.6%3A35b-a3b-coding). The launcher does not substitute a different model automatically.

## Ollama installation or startup fails

The helper uses the official Ollama Linux installer and starts `ollama serve` bound to `127.0.0.1:11434`. Check `/kaggle/working/ollama-server.log`, available disk space, Kaggle Internet access and the NVIDIA driver. The helper does not replace Kaggle's PyTorch/CUDA installation.

## 64K context or model loading runs out of memory

The model is approximately 23–24 GB, before runtime and KV-cache overhead. Dual T4 cards provide a nominal 32 GB combined VRAM, not one contiguous allocation. Ollama automatically distributes layers, but context cache and other overhead still need memory on the devices. The notebook requests `num_ctx 65536`; it will not silently lower context or swap models. If memory is insufficient, stop and reassess rather than treating a partial load as success.

## 64K context verification fails

The helper checks Ollama `/api/show` for the Modelfile parameter `num_ctx 65536` and checks native context metadata when exposed. If the parameter is absent or the model metadata reports a smaller native context, verification fails.

## Dual-GPU placement is not verified

The helper first confirms both GPUs are visible, then after a real inference checks `ollama ps`, Ollama runner process IDs, GPU UUIDs and per-device compute memory. If either GPU lacks an Ollama runner allocation, dual-GPU placement is not verified. Other GPU processes do not count as Ollama allocation evidence.

## Ollama cache is not restored

Attach the private Ollama dataset and verify it contains `ollama-cache-manifest.json`, native `manifests/` and `blobs/` relative paths, and every flattened file. The helper validates safe paths, sizes and SHA-256. A Hugging Face snapshot or old vLLM cache is not compatible.

## Gateway rejects API calls

The gateway at `127.0.0.1:8000` checks the bearer key for allowed `/v1/*` routes. Use the exact key from the final notebook cell. The gateway strips Authorization before forwarding to the loopback Ollama server. Do not expose port 11434 directly.

## Cloudflare Quick Tunnel does not connect

The tunnel points only to the authenticated gateway and uses HTTP/2 over IPv4. Check Kaggle Internet/egress access and `/kaggle/working/cloudflared-ollama.log`. A Quick Tunnel URL is temporary and must be refreshed after a restart.

## Dashboard token/s is unavailable

The dashboard calculates output tokens/sec from Ollama's real `eval_count / eval_duration` fields returned by `/api/chat`. The value is unavailable until a dashboard chat response provides those fields; no synthetic or estimated number is displayed.

## OpenCode returns 401 or hangs

- Verify `OLLAMA_API_KEY` in the same shell/session that launches OpenCode.
- Ensure the provider base URL ends in `/v1`.
- Confirm model ID `ollama-kaggle/qwen3.6-35b-coding-64k`.
- Run the notebook's public authenticated inference test first.
- Keep the Kaggle session and tunnel alive.

## Kaggle session ends

The monitor cannot override Kaggle execution limits, quotas, inactivity handling or infrastructure shutdown. This notebook is a temporary inference endpoint, not a persistent server.
