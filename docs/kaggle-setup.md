# Kaggle setup — Ollama Qwen3.6 launcher

The **Open in Kaggle** badge imports the existing notebook. It does not grant access to private datasets or Secrets.

## First run

- [ ] Import `notebooks/Strata_Kaggle_Launcher.ipynb` from the migration branch.
- [ ] Enable Internet and select dual NVIDIA T4 GPUs.
- [ ] Add Kaggle Secret `KAGGLE_API_TOKEN` and enable notebook access.
- [ ] Set `KAGGLE_USERNAME` in the configuration cell.
- [ ] Keep the exact source tag `qwen3.6:35b-a3b-coding`, GGUF Q4_K_M quantization and served alias `qwen3.6-35b-coding-64k`.
- [ ] Review the upstream model license before enabling private cache upload.
- [ ] Run the existing 21 cells in order and review the Ollama GPU preflight.
- [ ] Confirm `/api/show` verifies `num_ctx 65536`.
- [ ] Confirm local/public gateway auth and real inference before using OpenCode.

## Dual-T4 and context

The Ollama library lists the source model at approximately 23–24 GB in GGUF Q4_K_M and reports 256K native context. The helper verifies model family, GGUF format, tokenizer metadata, chat template and quantization before loading. The launcher requests 65,536 context through a Modelfile. Model weights, runtime overhead and KV cache must all fit in the available VRAM. Dual T4 does not guarantee a 64K run.

Ollama performs automatic layer placement; this is not vLLM tensor parallelism. After inference, the helper inspects compute-process PIDs and GPU UUIDs and requires Ollama runner memory allocations on both devices before reporting dual-GPU placement as verified.

## Returning sessions: restore caches

- [ ] Attach your private Ollama model-store dataset and environment dataset using **Add Input**.
- [ ] Keep the dataset slug and source model tag consistent with the configuration.
- [ ] Confirm `ollama-cache-manifest.json` validation succeeds.
- [ ] Confirm every restored blob and manifest has the expected size and SHA-256.
- [ ] Confirm Ollama reports the requested model and 65,536 `num_ctx`.

Only Ollama-native `manifests/` and `blobs/` are restored. Legacy Hugging Face/vLLM snapshots are intentionally rejected.

## Private cache upload

- `ollama-model-qwen36-35b-a3b-coding`: Ollama manifests and blobs. Upload requires explicit model-license confirmation.
- `ollama-environment-cache`: portable runtime metadata and optional cloudflared binary. Ollama is installed per runtime.

The uploader does not request public visibility. Verify that both datasets remain private in Kaggle.

## Dashboard and monitoring

The dashboard is served from the gateway root. Dashboard chat uses Ollama `/api/chat` and displays output tokens/sec only when Ollama returns real `eval_count` and `eval_duration`. GPU data comes from NVIDIA tools. Monitoring does not bypass Kaggle execution limits or guarantee uptime.
