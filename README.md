# Qwen3.6-35B-A3B on Kaggle GPU

[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Kaggle%20GPU-20BEFF)
![Model](https://img.shields.io/badge/model-Qwen3.6--35B--A3B-blue)

**This repository contains a Kaggle notebook for running Qwen3.6-35B-A3B with Strata, optionally saving model/runtime caches to your own private Kaggle Datasets, and exposing an authenticated OpenAI-compatible endpoint through a temporary Cloudflare Quick Tunnel.**

## Repository details

| Item | Details |
|---|---|
| Repository | `rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle` |
| Main notebook | `notebooks/Strata_Kaggle_Launcher.ipynb` |
| Model | Qwen3.6-35B-A3B |
| Strata model family | `qwen36` |
| Quantization | `UD-Q4_K_XL` (Unsloth Dynamic 4-bit GGUF) |
| Context setting | `64k` |
| Intended accelerator | Kaggle NVIDIA GPU |
| API access | Temporary HTTPS endpoint with API-key protection |
| Client example | OpenCode Desktop |

## Open this repository's notebook in Kaggle

[**Import this notebook into Kaggle →**](https://kaggle.com/kernels/welcome?src=https://github.com/rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb)

Or use the **Open in Kaggle** badge at the top of this README. It points to the notebook in **this repository**, not the original DevZoneX repository.

If the import page does not open automatically:

1. Open [Kaggle's notebook import page](https://www.kaggle.com/notebooks/welcome).
2. Choose **Load from URL**.
3. Paste this exact URL:

```text
https://github.com/rupenkashyap99-sys/Run-qwen3.6-35b-a3b-coding-kaggle/blob/main/notebooks/Strata_Kaggle_Launcher.ipynb
```

The import creates a copy in your Kaggle account. It does not automatically attach your private Kaggle Datasets or share your Kaggle Secrets.

## Model and resource notes

The notebook is preset to:

```python
MODEL_FAMILY = "qwen36"
MODEL_VARIANT = "UD-Q4_K_XL"
CONTEXT = "64k"
VISION = "off"
GPU_IDS = ""
```

- **Model:** Qwen3.6-35B-A3B — 35B total parameters and approximately 3B active parameters per token.
- **Model files:** Strata's model guide lists approximately 22.9 GB for the Q4 model and about 0.9 GB for the picture-reader file. Vision is disabled in this notebook by default.
- **Memory:** The Strata guide gives roughly 32 GB system RAM as a planning figure for this quantization. This is not a guarantee of fit. The 64K context setting adds memory pressure; actual requirements depend on GPU VRAM, available system RAM, engine settings and the runtime.
- **Hardware support:** The Qwen3.6 Strata path supports NVIDIA and AMD GPUs. This repository targets Kaggle's available NVIDIA GPU accelerators.

These are upstream planning estimates, not results guaranteed for every Kaggle session. The notebook has not been validated on every GPU/account configuration. Review the generated Strata launch plan before allowing large downloads.

Model reference: [Strata Qwen3.6-35B-A3B compatibility guide](https://github.com/Niko1221/Strata/blob/main/docs/MODELS.md#qwen36-35b-a3b).

## What the notebook does

1. Checks Kaggle environment, GPU visibility, Internet access, secrets and attached datasets.
2. Lets you configure the Strata model, context length, GPU selection and cache behavior.
3. Restores your own model/runtime cache datasets when attached, or installs Strata and fetches required files.
4. Displays the Strata launch plan so you can review it before starting.
5. Launches the model and starts/reuses a Cloudflare Quick Tunnel.
6. Checks the health endpoint and verifies API-key protection and authenticated generation.
7. Optionally uploads model and runtime caches to separate Kaggle Datasets owned by you.
8. Prints the temporary OpenAI-compatible base URL and connection details for OpenCode.

## Setup

### 1. Configure Kaggle

- Import the notebook using the button or URL above.
- Enable **Internet** and select an available NVIDIA GPU accelerator.
- Add a Kaggle API token under **Add-ons → Secrets** with the exact name `KAGGLE_API_TOKEN`.
- Enable access to that secret for the imported notebook.

Never paste your Kaggle token into notebook source, GitHub, screenshots or chat.

### 2. Edit the notebook configuration

In the **USER CONFIGURATION** cell, replace the placeholder with your Kaggle username:

```python
KAGGLE_USERNAME = "your-kaggle-username"
```

The model is preset to Qwen3.6-35B-A3B, Q4, with a 64K context. If the launch plan reports insufficient resources, reduce the context setting and review the plan again.

### 3. Run cells in order

Run the notebook from top to bottom. Read the plan output before allowing the model download or launch. Wait for the health and authenticated API checks to pass before connecting a client.

### 4. Optional private cache datasets

The notebook can save two separate caches under your Kaggle account:

- `strata-model-qwen36-ud-q4_k_xl` — model files and manifest.
- `strata-runtime-cache` — Strata runtime cache and manifest.

Attach your own datasets through **Add Input** when starting a later session. Keep both datasets private. Model-cache upload is gated by an explicit license/private-storage confirmation in the notebook. Check the model terms before enabling it.

### 5. Connect OpenCode

After the notebook starts successfully:

1. Copy the current HTTPS base URL printed by the notebook.
2. Retrieve the API key privately using the Strata command shown in the notebook.
3. Add the printed provider configuration to your OpenCode configuration.
4. Keep the Kaggle session and tunnel running while using the endpoint.

The Quick Tunnel URL is temporary and can change after a restart. Update the OpenCode base URL when that happens. Do not share the URL or API key publicly.

## Security notes

- Never commit Kaggle tokens, API keys, OpenCode key files, model weights or runtime archives.
- Do not print secrets in notebook output.
- Verify that unauthenticated API requests are rejected before using the public tunnel.
- Keep cache datasets private and confirm their visibility in Kaggle.
- Stop the server and tunnel when finished. A Kaggle notebook session is not a permanent production server.

## Project files

- `notebooks/Strata_Kaggle_Launcher.ipynb` — main Kaggle notebook.
- `scripts/strata_kaggle.py` — helper functions for setup, cache restore/upload, launch and checks.
- `tests/test_strata_kaggle.py` — helper tests.
- `docs/kaggle-setup.md` — Kaggle setup notes.
- `docs/opencode-setup.md` — OpenCode connection notes.
- `docs/troubleshooting.md` — troubleshooting guide.

## Development checks

Run these commands in a Python environment:

```bash
python -m pip install --upgrade pytest
python -m compileall -q scripts tests
python -m pytest -q
```

Passing unit tests does not replace a full Kaggle integration test of model download, launch, tunnel security, cache restore and OpenCode connectivity.

## License

Original repository code and documentation are licensed under [MIT](LICENSE). Qwen model files, Strata and other third-party components retain their own licenses and terms.
