# OpenCode connection — Ollama on Kaggle

1. Keep the Kaggle Ollama process, authenticated gateway and Cloudflare Quick Tunnel running.
2. Copy the current HTTPS URL printed by the notebook.
3. Copy the API key from the final notebook cell privately.
4. Set `OLLAMA_API_KEY` on the computer running OpenCode.
5. Merge the generated `providers.ollama-kaggle` provider entry into your existing OpenCode config. Preserve unrelated providers.
6. Use model ID `ollama-kaggle/qwen3.6-35b-coding-64k`.
7. Restart OpenCode and start a fresh session after changing provider/context settings.

The provider uses `@opencode/ai/providers/openai-compatible`, a base URL ending in `/v1`, and the environment reference `{env:OLLAMA_API_KEY}`.

## Verify the desktop client end-to-end

Run these commands in the same shell environment that launches OpenCode:

```bash
opencode models
opencode run --model ollama-kaggle/qwen3.6-35b-coding-64k "Reply exactly: OpenCode to Kaggle Ollama connection verified."
```

PASS only when the model appears in `opencode models` and the run command returns the requested response. Kaggle-side inference does not prove that OpenCode has loaded the provider config or sent the API key.

## Set the API key

Linux/macOS:

```bash
export OLLAMA_API_KEY="paste-the-key-locally"
```

Windows PowerShell:

```powershell
$env:OLLAMA_API_KEY = "paste-the-key-locally"
```

Do not put the real key in a Git-tracked config file, GitHub issue, screenshot or chat. The Quick Tunnel URL is temporary and changes after a restart.
