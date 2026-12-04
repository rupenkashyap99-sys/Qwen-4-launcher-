# OpenCode connection — vLLM

1. Keep the Kaggle vLLM server and Cloudflare Quick Tunnel running.
2. Copy the current HTTPS URL printed by the notebook.
3. Copy the API key from the final notebook cell privately.
4. Set the environment variable `VLLM_API_KEY` on the computer running OpenCode.
5. Merge the generated `vllm-kaggle` provider entry into the existing `provider` object in your OpenCode config. Do not replace unrelated providers.
6. Use the exact model ID printed by the notebook.
7. Restart OpenCode and select `vllm-kaggle/Qwen/Qwen3.6-35B-A3B-FP8` (or the exact selected model ID).
8. Start a fresh OpenCode session after changing provider/context settings.

The provider uses `@ai-sdk/openai-compatible`, a base URL ending in `/v1`, and the environment reference `{env:VLLM_API_KEY}`.

## Verify the desktop client end-to-end

Run these commands on the same computer and in the same shell environment that launches OpenCode:

```bash
opencode models vllm-kaggle
opencode run --model vllm-kaggle/Qwen/Qwen3.6-35B-A3B-FP8 "Reply exactly: OpenCode to Kaggle vLLM connection verified."
```

PASS only when the model-list command shows the configured model and the run command returns the requested response. This is a separate client-side test: successful Kaggle `/v1/chat/completions` verification does not itself prove that OpenCode can read its config, resolve the provider/model ID, or send the API key.

## Set the API key

Linux/macOS shell:

```bash
export VLLM_API_KEY="paste-the-key-locally"
```

Windows PowerShell for the current session:

```powershell
$env:VLLM_API_KEY = "paste-the-key-locally"
```

Do not put the real key in a Git-tracked config file, GitHub issue, screenshot or chat. The Quick Tunnel URL is temporary and changes after a tunnel restart.
