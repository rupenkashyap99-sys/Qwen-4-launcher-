"""Structure-preserving Kaggle helpers for Qwen3.6 through the Ollama runtime."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import platform
import re
import shutil
import signal
import queue
import threading
import subprocess
import sys
import time
import secrets
import importlib.metadata
from pathlib import Path, PurePosixPath
from itertools import combinations
from typing import Any, Callable

WORKING = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input/datasets")
VLLM_LOG = WORKING / "ollama-server.log"
API_KEY_FILE = Path("/tmp/ollama_api_key")
MODEL_CACHE_FORMAT = "ollama.model-store.v1"
RUNTIME_CACHE_FORMAT = "ollama.environment-cache.v1"
CLOUDFLARED_BIN = Path("/root/.local/bin/cloudflared")
LAST_SELECTED_GPU_IDS: list[int] = []


def log(message: str) -> None:
    print("[Ollama Kaggle] " + redact(str(message)), flush=True)

def redact(text: str) -> str:
    text = re.sub(r"(?i)(authorization\s*:\s*bearer\s+)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(KAGGLE_API_TOKEN\s*=\s*)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(VLLM_API_KEY|OLLAMA_API_KEY)(\s*=\s*)\S+", r"\1\2<redacted>", text)
    text = re.sub(r"(?i)(--api-key\s+)\S+", r"\1<redacted>", text)
    return text

def run_command(command: list[str], *, check: bool = True, timeout: int | None = None,
                env: dict[str, str] | None = None, capture: bool = True) -> subprocess.CompletedProcess[str]:
    safe_command = redact(" ".join(command))
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE if capture else None,
                            stderr=subprocess.STDOUT if capture else None, env=env,
                            timeout=timeout, check=False)
    output = redact((result.stdout or "") if capture else "")
    if output.strip():
        print(output, end="" if output.endswith("\n") else "\n", flush=True)
    result.stdout = output if capture else None
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {safe_command}\n{output[-5000:]}")
    return result


def kaggle_env(username: str, secret_name: str = "KAGGLE_API_TOKEN") -> dict[str, str]:
    if not username or username.lower().startswith("your-"):
        raise ValueError("Set KAGGLE_USERNAME in the notebook configuration cell.")
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret(secret_name).strip()
    except Exception as exc:
        raise RuntimeError(
            "Kaggle Secret " + secret_name + " was not available. Add it in Add-ons > Secrets, "
            "enable notebook access, and rerun. Do not paste the token into notebook code."
        ) from exc
    if not token:
        raise RuntimeError("Kaggle Secret " + secret_name + " is empty.")
    # Keep credentials outside the saved notebook workspace and never print the token.
    home = Path("/tmp/vllm-kaggle-home")
    config = home / ".kaggle"
    config.mkdir(parents=True, exist_ok=True)
    token_path = config / "access_token"
    token_path.write_text(token + "\n", encoding="utf-8")
    token_path.chmod(0o600)
    env = os.environ.copy()
    env.update({
        "HOME": str(home),
        "TMPDIR": "/kaggle/working/tmp",
        "XDG_CACHE_HOME": str(home / ".cache"),
        "KAGGLE_CONFIG_DIR": str(config),
        "KAGGLE_USERNAME": username,
    })
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLE_CONFIG_DIR"] = str(config)
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["TMPDIR"] = env["TMPDIR"]
    os.environ["XDG_CACHE_HOME"] = env["XDG_CACHE_HOME"]
    log("Kaggle Secret loaded into a temporary credential directory (value hidden).")
    return env


def install_kaggle_cli(env: dict[str, str] | None = None) -> None:
    run_command([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade", "kaggle"],
                timeout=900, env=env)
    run_command(["kaggle", "--version"], timeout=60, env=env)


def _directory_snapshot(path: Path) -> tuple[int, int]:
    """Return file count and total bytes without following symlinks."""
    count = 0
    size = 0
    if not path.exists():
        return count, size
    for root, dirs, files in os.walk(path, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
        for name in files:
            file_path = Path(root) / name
            try:
                if file_path.is_symlink():
                    continue
                stat = file_path.stat()
                count += 1
                size += stat.st_size
            except OSError:
                continue
    return count, size


def run_streaming(command: list[str], *, check: bool = True, timeout: int | None = None,
                  env: dict[str, str] | None = None,
                  heartbeat_interval: float | None = None,
                  heartbeat_label: str = "Command",
                  progress_paths: list[Path] | None = None) -> subprocess.CompletedProcess[str]:
    """Run a command while streaming output and reporting real directory-size heartbeats."""
    child_env = os.environ.copy()
    if env:
        child_env.update(env)
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    child_env.setdefault("PYTHONIOENCODING", "utf-8")
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env,
        bufsize=8192, start_new_session=True,
    )
    if process.stdout is None:
        raise RuntimeError("Could not capture process output.")
    output_queue: queue.Queue[bytes | None] = queue.Queue()
    captured: list[str] = []

    def pump() -> None:
        pending = bytearray()
        try:
            while True:
                chunk = process.stdout.read1(4096)
                if not chunk:
                    break
                pending.extend(chunk)
                while True:
                    split_at = next((i for i, byte in enumerate(pending) if byte in (10, 13)), None)
                    if split_at is None:
                        break
                    separator = pending[split_at]
                    piece = bytes(pending[:split_at + 1])
                    del pending[:split_at + 1]
                    # Combine CRLF into one newline event.
                    if separator == 13 and pending[:1] == b"\n":
                        piece += b"\n"
                        del pending[:1]
                    output_queue.put(piece)
            if pending:
                output_queue.put(bytes(pending))
        finally:
            output_queue.put(None)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout if timeout is not None else None
    last_heartbeat = time.monotonic()
    previous_snapshots: dict[str, tuple[int, int]] = {}
    reached_eof = False
    try:
        while not reached_eof:
            if deadline is not None and time.monotonic() >= deadline and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                raise TimeoutError(
                    f"Command timed out after {timeout}s: {' '.join(command)}. "
                    f"Recent output: {redact(''.join(captured)[-3000:])}"
                )
            try:
                item = output_queue.get(timeout=0.5)
            except queue.Empty:
                now = time.monotonic()
                if heartbeat_interval and now - last_heartbeat >= heartbeat_interval and process.poll() is None:
                    details = []
                    for path in progress_paths or []:
                        count, size = _directory_snapshot(path)
                        label = str(path)
                        current = (count, size)
                        previous = previous_snapshots.get(label)
                        change = ""
                        if previous is not None:
                            delta = size - previous[1]
                            if delta > 0:
                                change = f", +{delta / (1024**2):.1f} MiB since last check"
                        details.append(f"{path}: {count} files, {size / (1024**3):.2f} GiB{change}")
                        previous_snapshots[label] = current
                    print(f"[vLLM Kaggle] {heartbeat_label} still running ({int(now - (deadline - timeout)) if deadline and timeout else int(now - last_heartbeat)}s elapsed)."
                          + (("\n  " + "\n  ".join(details)) if details else ""), flush=True)
                    last_heartbeat = now
                continue
            if item is None:
                reached_eof = True
                continue
            text_piece = item.decode("utf-8", errors="replace")
            safe_piece = redact(text_piece)
            captured.append(text_piece)
            if text_piece.endswith("\r") and not text_piece.endswith("\r\n"):
                print("\r" + safe_piece.rstrip("\r"), end="", flush=True)
            else:
                print(safe_piece, end="" if safe_piece.endswith("\n") else "\n", flush=True)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        reader.join(timeout=2)
        process.stdout.close()

    output = redact("".join(captured))
    completed = subprocess.CompletedProcess(command, process.returncode, output, None)
    if check and completed.returncode != 0:
        raise RuntimeError(
            f"Command failed ({completed.returncode}): {' '.join(command)}\n"
            + output[-5000:]
        )
    return completed


def _gpu_names() -> list[str]:
    return [gpu["name"] for gpu in _gpu_inventory()]

def _gpu_inventory() -> list[dict[str, Any]]:
    query = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,memory.used,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"]
    try:
        result = subprocess.run(query, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, check=True)
    except Exception:
        return []
    rows = []
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 8:
            continue
        try:
            row = {"index": int(fields[0]), "name": fields[1], "memory_total_mib": int(float(fields[2])),
                   "memory_free_mib": int(float(fields[3])), "utilization_percent": int(float(fields[4])),
                   "memory_used_mib": int(float(fields[5])),
                   "temperature_c": int(float(fields[6])) if fields[6] not in {"N/A", "[Not Supported]"} else None,
                   "power_w": float(fields[7]) if fields[7] not in {"N/A", "[Not Supported]"} else None,
                   "compute_capability": None}
            try:
                import torch
                if torch.cuda.is_available():
                    row["compute_capability"] = ".".join(map(str, torch.cuda.get_device_capability(row["index"])))
            except Exception:
                pass
            rows.append(row)
        except (TypeError, ValueError):
            continue
    return rows


def hardware_summary() -> dict[str, Any]:
    inventory = _gpu_inventory()
    try:
        import torch
        torch_info = {"version": torch.__version__, "cuda_available": torch.cuda.is_available(),
                      "cuda_version": torch.version.cuda, "gpu_count": torch.cuda.device_count()}
    except Exception as exc:
        torch_info = {"available": False, "error": str(exc)}
    driver_version = None
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                timeout=10, check=False)
        driver_version = (driver.stdout or "").splitlines()[0].strip() if driver.returncode == 0 and driver.stdout.strip() else None
    except Exception:
        pass
    return {"platform": platform.platform(), "machine": platform.machine(), "nvidia_driver": driver_version,
            "gpu_count": len(inventory),
            "gpu_names": [g["name"] for g in inventory], "gpus": inventory, "torch": torch_info}

def default_gpu_list() -> str:
    return ",".join(str(g["index"]) for g in _gpu_inventory())

def find_attached_dataset(owner: str, slug: str, marker: str | None = None) -> Path | None:
    exact = INPUT_ROOT / owner / slug
    if exact.is_dir() and (marker is None or (exact / marker).is_file()):
        return exact
    if not INPUT_ROOT.exists():
        return None
    marker_name = marker or "dataset-metadata.json"
    for candidate in INPUT_ROOT.rglob(marker_name):
        parent = candidate.parent
        if parent.name == slug and (parent.parent.name == owner or owner in parent.parts):
            return parent
    return None


def restore_runtime_cache(owner: str, slug: str) -> bool:
    """Restore portable environment metadata and cloudflared, never GPU-specific Python binaries."""
    ds = find_attached_dataset(owner, slug, "runtime-manifest.json")
    if not ds:
        log("No environment cache attached; vLLM will be installed for this runtime.")
        return False
    try:
        meta = json.loads((ds / "runtime-manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Cannot read vLLM environment-cache manifest.") from exc
    if meta.get("format") != RUNTIME_CACHE_FORMAT:
        log("Attached environment cache is incompatible; skipping restore.")
        return False
    if str(meta.get("python", "")).split(".")[:2] != platform.python_version().split(".")[:2]:
        log("Cached Python differs; rebuilding the environment.")
    binary = ds / "cloudflared"
    if binary.is_file():
        CLOUDFLARED_BIN.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(binary, CLOUDFLARED_BIN)
        CLOUDFLARED_BIN.chmod(0o755)
        log("Restored portable cloudflared binary.")
    log("Environment metadata restored; vLLM will be installed/validated for this CUDA runtime.")
    return True

def install_vllm_if_missing(env: dict[str, str] | None = None) -> str:
    """Install and import-check vLLM against the active Kaggle PyTorch/CUDA/driver stack."""
    try:
        import torch
    except Exception as exc:
        raise RuntimeError("PyTorch is unavailable; select a Kaggle NVIDIA GPU runtime.") from exc
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA is unavailable in the active PyTorch build; enable a Kaggle NVIDIA GPU runtime.")
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("nvidia-smi is unavailable; NVIDIA driver/runtime cannot be verified.")
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, check=False,
    )
    if driver.returncode or not (driver.stdout or "").strip():
        raise RuntimeError("NVIDIA driver check failed: " + redact(driver.stderr or driver.stdout or "no driver details"))
    if not shutil.which("uv"):
        run_command([sys.executable, "-m", "pip", "install", "--quiet", "uv"], timeout=300, env=env)
    from packaging.version import Version
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        version = ""
    if not version or Version(version) < Version("0.19.0"):
        run_streaming(["uv", "pip", "install", "--system", "--torch-backend=auto", "vllm>=0.19.0"],
                      timeout=3600, env=env, heartbeat_interval=30, heartbeat_label="vLLM installation")
        version = importlib.metadata.version("vllm")
    if Version(version) < Version("0.19.0"):
        raise RuntimeError("Installed vLLM " + version + " is older than required 0.19.0.")
    try:
        import vllm
    except Exception as exc:
        raise RuntimeError(
            "vLLM is installed but cannot import with this Kaggle PyTorch/CUDA/driver stack. "
            "Inspect the original import error; do not replace PyTorch blindly."
        ) from exc
    if not torch.cuda.is_available():
        raise RuntimeError("vLLM import completed but CUDA is unavailable.")
    log("Verified vLLM " + version + " / PyTorch " + str(torch.__version__)
        + " / CUDA " + str(torch.version.cuda) + " / NVIDIA driver " + driver.stdout.strip().splitlines()[0])
    return version

def _copy_verified(
    src: Path,
    dst: Path,
    progress_callback: Callable[[int, Path, str], None] | None = None,
) -> tuple[int, bool]:
    """Copy one verified file and optionally report byte-level progress events."""
    expected = src.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    if progress_callback:
        progress_callback(0, dst, "start")

    # Copy mode must materialize symlinked input files into local storage.
    if dst.is_symlink():
        dst.unlink()
    elif dst.is_file() and dst.stat().st_size == expected and _sha256(dst) == _sha256(src):
        if progress_callback:
            progress_callback(0, dst, "complete")
        return expected, False

    temp = dst.with_name(dst.name + ".part")
    temp.unlink(missing_ok=True)
    try:
        with src.open("rb") as inp, temp.open("wb") as out:
            while True:
                chunk = inp.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                if progress_callback:
                    progress_callback(len(chunk), dst, "progress")
            out.flush()
            os.fsync(out.fileno())
        if temp.stat().st_size != expected:
            raise RuntimeError("Size verification failed: " + src.name)
        temp.replace(dst)
    except Exception:
        temp.unlink(missing_ok=True)
        raise

    if progress_callback:
        progress_callback(0, dst, "complete")
    return expected, True


def restore_model_cache(owner: str, slug: str, data_dir: Path, workers: int = 8,
                        family: str | None = None, variant: str | None = None,
                        restore_mode: str = "copy", model_id: str | None = None) -> bool:
    """Restore a private Hugging Face snapshot with manifest, size and SHA-256 validation."""
    if restore_mode not in {"copy", "symlink"}:
        raise ValueError("restore_mode must be 'copy' or 'symlink'.")
    ds = find_attached_dataset(owner, slug, "manifest.json")
    if not ds:
        log("Model cache not attached; Hugging Face will download the selected checkpoint.")
        return False
    try:
        manifest = json.loads((ds / "manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Cannot read Hugging Face cache manifest.") from exc
    if manifest.get("format") != MODEL_CACHE_FORMAT:
        log("Attached dataset is not a vLLM Hugging Face model cache; skipping.")
        return False
    if model_id and manifest.get("model_id") != model_id:
        raise RuntimeError("Attached model cache does not match MODEL_ID.")
    entries = manifest.get("files", [])
    if not entries:
        raise RuntimeError("Model cache manifest is empty.")
    data_dir.mkdir(parents=True, exist_ok=True)
    validated = []
    for item in entries:
        rel = PurePosixPath(item["relative_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError("Unsafe model-cache path: " + str(rel))
        source = ds / item["dataset_name"]
        size = int(item["size"])
        if not source.is_file() or source.stat().st_size != size:
            raise RuntimeError("Model cache file missing or size mismatch: " + item["dataset_name"])
        if item.get("sha256") and _sha256(source) != item["sha256"]:
            raise RuntimeError("Model cache SHA-256 mismatch: " + item["dataset_name"])
        validated.append((source, data_dir.joinpath(*rel.parts), size))
    if restore_mode == "symlink":
        for source, target, size in validated:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() and target.resolve() == source.resolve():
                continue
            if target.is_symlink():
                target.unlink()
            elif target.exists():
                if target.is_file() and target.stat().st_size == size and _sha256(target) == _sha256(source):
                    continue
                if target.is_file():
                    target.unlink()
                else:
                    raise RuntimeError("Restore target contains unexpected content: " + str(target))
            target.symlink_to(source.resolve())
        log("Model cache restored using symlinks.")
        return True
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(_copy_verified, source, target) for source, target, _ in validated]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    log("Hugging Face model snapshot restored and size-verified.")
    return True

def _cached_model_path(data_dir: Path, family: str = "", variant: str = "") -> Path | None:
    """Return a complete HF snapshot, not just a directory with tokenizer metadata."""
    if not (data_dir / "config.json").is_file() or not (data_dir / "tokenizer_config.json").is_file():
        return None
    if not any((data_dir / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        return None
    weights = [path for path in data_dir.glob("*.safetensors") if path.is_file()]
    if not weights or sum(path.stat().st_size for path in weights) < 1024**3:
        return None
    return data_dir

def _model_source_args(data_dir: Path, family: str = "", variant: str = "") -> list[str]:
    cached = _cached_model_path(data_dir, family, variant)
    return [str(cached)] if cached else []

def verify_model_config(model_path: Path, model_id: str, max_model_len: int,
                        quantization: str = "compressed-tensors") -> dict[str, Any]:
    config_file, tokenizer_file = model_path / "config.json", model_path / "tokenizer_config.json"
    if not config_file.is_file() or not tokenizer_file.is_file():
        raise RuntimeError("Checkpoint incomplete: config.json and tokenizer_config.json are required.")
    config = json.loads(config_file.read_text(encoding="utf-8"))
    supported_model_types = {"qwen3_5_text", "qwen3_5"}
    supported_architectures = {"Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration"}
    architectures = set(config.get("architectures", []))
    if config.get("model_type") not in supported_model_types or not architectures.intersection(supported_architectures):
        raise RuntimeError("Unsupported Qwen3.8 text checkpoint architecture: "
                           + str(config.get("model_type")) + " / " + str(config.get("architectures")))
    text_cfg = config.get("text_config", {})
    native_context = int(text_cfg.get("max_position_embeddings", config.get("max_position_embeddings", 0)))
    if native_context and max_model_len > native_context:
        raise RuntimeError(f"Requested {max_model_len} tokens exceeds native context {native_context}.")
    declared = config.get("quantization_config", {}).get("quant_method")
    if quantization and declared != quantization:
        raise RuntimeError(f"Checkpoint declares {declared} quantization, not {quantization}.")
    if not any((model_path / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
        raise RuntimeError("Checkpoint tokenizer files are missing.")
    weight_files = list(model_path.glob("*.safetensors"))
    if not weight_files or sum(path.stat().st_size for path in weight_files) < 1024**3:
        raise RuntimeError("Checkpoint safetensors are missing or unexpectedly small; refusing incomplete model launch.")
    weight_bytes = sum(path.stat().st_size for path in weight_files)
    return {"model_id": model_id, "architecture": config["architectures"][0],
            "model_type": config["model_type"], "native_context": native_context,
            "quantization": declared or "none", "weight_size_gb": round(weight_bytes / (1024**3), 2)}


def download_model(model_id: str, model_cache_dir: Path, revision: str = "main") -> Path:
    from huggingface_hub import snapshot_download
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    if not _cached_model_path(model_cache_dir):
        log("Downloading Hugging Face checkpoint " + model_id + "; this is a large first download.")
        snapshot_download(repo_id=model_id, revision=revision, local_dir=str(model_cache_dir))
    else:
        log("Reusing existing Hugging Face snapshot at " + str(model_cache_dir))
    if not _cached_model_path(model_cache_dir):
        raise RuntimeError("Download did not produce a complete Hugging Face snapshot.")
    return model_cache_dir


def validate_tensor_parallel(tensor_parallel_size: int, auto_tensor_parallel: bool,
                             gpu_memory_utilization: float = 0.90,
                             model_size_gb: float = 16.4) -> tuple[int, list[int]]:
    """Choose a compatible GPU group by available VRAM, not by device enumeration order."""
    inventory = _gpu_inventory()
    if not inventory:
        raise RuntimeError("No visible NVIDIA GPUs detected.")
    if not 0.1 <= gpu_memory_utilization <= 0.98:
        raise ValueError("GPU_MEMORY_UTILIZATION must be between 0.10 and 0.98.")
    if model_size_gb <= 0:
        raise ValueError("Model checkpoint size must be positive.")

    def compatible(group: tuple[dict[str, Any], ...], tp: int) -> bool:
        if any(not gpu.get("compute_capability")
               or tuple(map(int, gpu["compute_capability"].split("."))) < (7, 5)
               for gpu in group):
            return False
        required_mib = (model_size_gb * 1024 / tp) / gpu_memory_utilization * 1.20
        return all(gpu.get("memory_free_mib", gpu["memory_total_mib"]) >= required_mib
                   for gpu in group)

    if auto_tensor_parallel:
        selected = None
        selected_group = None
        for tp in (1, 2, 4, 8):
            candidates = [group for group in combinations(inventory, tp) if compatible(group, tp)]
            if candidates:
                # Prefer the most balanced group with the greatest free-memory headroom.
                selected_group = max(
                    candidates,
                    key=lambda group: (
                        min(gpu.get("memory_free_mib", gpu["memory_total_mib"]) for gpu in group),
                        sum(gpu.get("memory_free_mib", gpu["memory_total_mib"]) for gpu in group),
                    ),
                )
                selected = tp
                break
        if selected is None or selected_group is None:
            details = [
                f"GPU {gpu['index']} {gpu['name']}: "
                f"{gpu.get('memory_free_mib', gpu['memory_total_mib']) / 1024:.1f} GiB free, "
                f"SM {gpu.get('compute_capability')}"
                for gpu in inventory
            ]
            raise RuntimeError(
                "No TP size among 1/2/4/8 has enough compatible GPU VRAM for the selected INT4 checkpoint "
                "and runtime headroom. Detected devices: " + "; ".join(details)
            )
    else:
        if tensor_parallel_size not in (1, 2, 4, 8):
            raise ValueError("TENSOR_PARALLEL_SIZE must be 1, 2, 4, or 8.")
        selected = tensor_parallel_size
        candidates = [group for group in combinations(inventory, selected) if compatible(group, selected)]
        if not candidates:
            raise RuntimeError(
                f"Requested TP={selected} has no compatible GPU combination with enough free VRAM; "
                "no fallback will be attempted."
            )
        selected_group = max(
            candidates,
            key=lambda group: (
                min(gpu.get("memory_free_mib", gpu["memory_total_mib"]) for gpu in group),
                sum(gpu.get("memory_free_mib", gpu["memory_total_mib"]) for gpu in group),
            ),
        )

    indices = [gpu["index"] for gpu in selected_group]
    log(f"Selected TP={selected}, GPU IDs={indices}")
    for gpu in inventory:
        log(f"GPU {gpu['index']}: {gpu['name']} | {gpu['memory_total_mib']/1024:.1f} GiB total | "
            f"{gpu.get('memory_free_mib', gpu['memory_total_mib'])/1024:.1f} GiB free | "
            f"SM {gpu['compute_capability']}")
    return selected, indices


def run_plan(model_id: str, model_path: Path, max_model_len: int,
             tensor_parallel_size: int, auto_tensor_parallel: bool,
             gpu_memory_utilization: float, max_num_seqs: int,
             quantization: str = "compressed-tensors") -> str:
    if max_num_seqs < 1:
        raise ValueError("MAX_NUM_SEQS must be >= 1.")
    info = verify_model_config(model_path, model_id, max_model_len, quantization)
    tp, gpu_ids = validate_tensor_parallel(tensor_parallel_size, auto_tensor_parallel, gpu_memory_utilization, info["weight_size_gb"])
    return json.dumps({"engine": "vLLM", "version_requirement": ">=0.19.0", **info,
                       "tensor_parallel_size": tp, "gpu_ids": gpu_ids, "max_model_len": max_model_len,
                       "gpu_memory_utilization": gpu_memory_utilization, "max_num_seqs": max_num_seqs,
                       "quantization": quantization}, indent=2)

def ensure_api_key(value: str | None = None) -> str:
    key = (value or os.environ.get("VLLM_API_KEY") or "").strip() or secrets.token_urlsafe(32)
    API_KEY_FILE.write_text(key + "\n", encoding="utf-8")
    API_KEY_FILE.chmod(0o600)
    os.environ["VLLM_API_KEY"] = key
    return key


def stop_vllm_server() -> None:
    global _PUBLIC_PROXY_SERVER, _CLOUDFLARED_PROCESS
    process = globals().get("_VLLM_PROCESS")
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log("vLLM server stopped.")
    tunnel = globals().get("_CLOUDFLARED_PROCESS")
    if tunnel is not None and tunnel.poll() is None:
        tunnel.terminate()
        try:
            tunnel.wait(timeout=10)
        except subprocess.TimeoutExpired:
            tunnel.kill()
            tunnel.wait(timeout=5)
        log("Cloudflare Quick Tunnel stopped.")
    if _PUBLIC_PROXY_SERVER is not None:
        _PUBLIC_PROXY_SERVER.shutdown()
        _PUBLIC_PROXY_SERVER.server_close()
        _PUBLIC_PROXY_SERVER = None
        globals()["_PUBLIC_PROXY_PORT"] = None
        log("Public API gateway stopped.")


def launch_vllm(model_id: str, model_path: Path, max_model_len: int,
                tensor_parallel_size: int, auto_tensor_parallel: bool,
                gpu_memory_utilization: float, max_num_seqs: int,
                quantization: str, api_port: int, api_key: str) -> str:
    global _VLLM_PROCESS, LAST_SELECTED_GPU_IDS
    if not model_id or not str(model_id).strip():
        raise ValueError("MODEL_ID must be a non-empty Hugging Face repository ID or local model label.")
    if int(max_model_len) < 1:
        raise ValueError("MAX_MODEL_LEN must be >= 1.")
    if int(max_num_seqs) < 1:
        raise ValueError("MAX_NUM_SEQS must be >= 1.")
    if not api_key or not str(api_key).strip():
        raise ValueError("A non-empty API key is required before starting vLLM.")
    info = verify_model_config(model_path, model_id, max_model_len, quantization)
    tp, gpu_ids = validate_tensor_parallel(tensor_parallel_size, auto_tensor_parallel, gpu_memory_utilization, info["weight_size_gb"])
    LAST_SELECTED_GPU_IDS = list(gpu_ids)
    if not 1 <= int(api_port) <= 65535:
        raise ValueError("API_PORT must be between 1 and 65535.")
    command = ["vllm", "serve", str(model_path), "--served-model-name", model_id, "--host", "127.0.0.1", "--port", str(api_port),
               "--tensor-parallel-size", str(tp), "--max-model-len", str(max_model_len),
               "--gpu-memory-utilization", str(gpu_memory_utilization), "--max-num-seqs", str(max_num_seqs),
               "--dtype", "half", "--enforce-eager", "--quantization", quantization,
               "--reasoning-parser", "qwen3", "--enable-auto-tool-choice",
               "--tool-call-parser", "qwen3_coder", "--disable-log-requests"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_ids))
    # vLLM reads VLLM_API_KEY directly; never place the secret in process arguments.
    env["VLLM_API_KEY"] = api_key
    VLLM_LOG.parent.mkdir(parents=True, exist_ok=True)
    with VLLM_LOG.open("w", encoding="utf-8") as log_file:
        _VLLM_PROCESS = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=env, start_new_session=True, text=True)
    log(f"Started vLLM PID {_VLLM_PROCESS.pid}; logs: {VLLM_LOG}; API key redacted.")
    return str(VLLM_LOG)

def last_selected_gpu_ids() -> list[int]:
    """Return the physical GPU IDs selected by the most recent vLLM launch."""
    return list(LAST_SELECTED_GPU_IDS)


def install_cloudflared_if_missing() -> None:
    os.environ["PATH"] = str(CLOUDFLARED_BIN.parent) + ":" + os.environ.get("PATH", "")
    discovered = shutil.which("cloudflared")
    if discovered:
        discovered_path = Path(discovered)
        if discovered_path.resolve() != CLOUDFLARED_BIN.resolve():
            CLOUDFLARED_BIN.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(discovered_path, CLOUDFLARED_BIN)
            CLOUDFLARED_BIN.chmod(0o755)
            log("Copied the discovered cloudflared binary to the configured launcher path.")
        run_command([str(CLOUDFLARED_BIN), "--version"], timeout=60)
        return
    machine = platform.machine().lower()
    asset = {"x86_64": "cloudflared-linux-amd64", "amd64": "cloudflared-linux-amd64",
             "aarch64": "cloudflared-linux-arm64", "arm64": "cloudflared-linux-arm64"}.get(machine)
    if not asset:
        raise RuntimeError("Unsupported cloudflared architecture: " + machine)
    CLOUDFLARED_BIN.parent.mkdir(parents=True, exist_ok=True)
    run_command(["curl", "-fL", "--retry", "3",
                 "https://github.com/cloudflare/cloudflared/releases/latest/download/" + asset,
                 "-o", str(CLOUDFLARED_BIN)], timeout=600)
    CLOUDFLARED_BIN.chmod(0o755)
    run_command([str(CLOUDFLARED_BIN), "--version"], timeout=60)

def _read_key() -> str:
    key = os.environ.get("VLLM_API_KEY", "").strip()
    if not key and API_KEY_FILE.is_file():
        key = API_KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise RuntimeError("vLLM API key is unavailable; run ensure_api_key().")
    return key

def wait_health(timeout_seconds: int = 900, api_port: int = 8000,
                expected_model: str | None = None) -> dict[str, Any]:
    import requests
    base, headers = f"http://127.0.0.1:{api_port}", {"Authorization": "Bearer " + _read_key()}
    deadline, last = time.time() + timeout_seconds, "no response"
    while time.time() < deadline:
        process = globals().get("_VLLM_PROCESS")
        if process is not None and process.poll() is not None:
            tail = VLLM_LOG.read_text(encoding="utf-8", errors="replace")[-4000:] if VLLM_LOG.exists() else ""
            raise RuntimeError("vLLM exited during startup. Recent logs:\n" + redact(tail))
        try:
            health = requests.get(base + "/health", timeout=5)
            if health.ok:
                models = requests.get(base + "/v1/models", headers=headers, timeout=10)
                ids = [x.get("id") for x in models.json().get("data", []) if isinstance(x, dict)] if models.ok else []
                if expected_model and expected_model not in ids:
                    last = "expected model not listed: " + str(ids)
                elif ids:
                    log("vLLM loaded model: " + ", ".join(ids))
                    return {"status": "ok", "loaded": True, "model": ids[0], "models": ids}
                else:
                    last = "authenticated /v1/models not ready (HTTP " + str(models.status_code) + ")"
            else:
                last = "health HTTP " + str(health.status_code)
        except Exception as exc:
            last = str(exc)
        time.sleep(5)
    raise TimeoutError("vLLM did not become healthy; last result: " + last)


def verify_local_api_auth(api_port: int = 8000, expected_model: str | None = None) -> dict[str, Any]:
    """Require unauthenticated local API rejection before any public tunnel is created."""
    import requests
    base = f"http://127.0.0.1:{api_port}"
    unauth = requests.get(base + "/v1/models", timeout=10)
    if unauth.status_code not in (401, 403):
        raise RuntimeError("Local unauthenticated /v1/models returned HTTP " + str(unauth.status_code) + "; refusing to expose the server.")
    response = requests.get(base + "/v1/models",
                            headers={"Authorization": "Bearer " + _read_key()}, timeout=15)
    if not response.ok:
        raise RuntimeError("Local authenticated /v1/models failed: HTTP " + str(response.status_code))
    model_ids = [row.get("id") for row in response.json().get("data", []) if isinstance(row, dict)]
    if expected_model and expected_model not in model_ids:
        raise RuntimeError("Local vLLM server does not advertise expected model " + expected_model)
    log("Local API authentication verified; unauthenticated requests are rejected.")
    return {"unauthenticated_status": unauth.status_code, "authenticated_status": response.status_code,
            "models": model_ids}

def _extract_tunnel_url(text: str) -> str | None:
    match = re.search(r"https://[A-Za-z0-9-]+\.trycloudflare\.com", text)
    return match.group(0) if match else None



def _public_path_allowed(path: str) -> bool:
    """Allow only canonical vLLM OpenAI API paths and the non-sensitive health check."""
    from urllib.parse import unquote, urlsplit
    raw_path = urlsplit(path).path
    # Reject encoded separators and backslashes instead of allowing path-normalization
    # differences between this gateway, the HTTP client and the upstream ASGI server.
    lowered = raw_path.lower()
    if "%2f" in lowered or "%5c" in lowered or "\\\\" in raw_path:
        return False
    decoded = unquote(raw_path)
    if "\\\\" in decoded or any(part in {".", ".."} for part in decoded.split("/")):
        return False
    clean_path = "/" + "/".join(part for part in decoded.split("/") if part)
    return (clean_path in {"/", "/dashboard", "/dashboard/login", "/dashboard/status", "/dashboard/chat", "/health", "/v1"}
            or clean_path.startswith("/v1/"))



_DASHBOARD_SESSIONS: dict[str, float] = {}
_DASHBOARD_SESSION_TTL = 12 * 60 * 60
_DASHBOARD_TPS_SNAPSHOTS: dict[str, tuple[float, float]] = {}
_DASHBOARD_TPS_LOCK = threading.Lock()


def _dashboard_generation_tps(session_token: str, metrics: dict[str, Any],
                              now: float | None = None) -> float | None:
    """Calculate measured aggregate output tokens/sec from Prometheus counter deltas."""
    counters = [float(value) for name, value in metrics.items()
                if name.endswith("generation_tokens_total")]
    if not counters:
        return None
    total = sum(counters)
    sampled_at = time.monotonic() if now is None else float(now)
    key = session_token or "__default__"
    with _DASHBOARD_TPS_LOCK:
        previous = _DASHBOARD_TPS_SNAPSHOTS.get(key)
        _DASHBOARD_TPS_SNAPSHOTS[key] = (sampled_at, total)
    if previous is None:
        return None
    elapsed = sampled_at - previous[0]
    delta = total - previous[1]
    if elapsed <= 0 or delta < 0:
        return None
    return delta / elapsed

_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen vLLM Dashboard</title>
<style>
:root{color-scheme:dark;--bg:#0b1020;--panel:#141c30;--line:#26334d;--muted:#9aa9c2;--green:#71e0a1;--blue:#82b5ff}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 10% 0,#18294a 0,transparent 35%),var(--bg);color:#eef4ff;font:15px system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1100px;margin:auto;padding:28px 18px 60px}.top{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
h1{font-size:25px;margin:0}.sub,.muted{color:var(--muted)}.pill{border:1px solid var(--line);border-radius:99px;padding:7px 12px;color:var(--green);font-size:12px}
.panel{background:linear-gradient(145deg,#172239,#111a2b);border:1px solid var(--line);border-radius:17px;padding:18px;margin-top:18px;box-shadow:0 12px 40px #0003}
input,textarea,button{font:inherit;border-radius:10px;border:1px solid var(--line);padding:12px;background:#0b1425;color:#eef4ff}
input,textarea{width:100%}button{cursor:pointer;background:#236b52;border-color:#328b69;font-weight:650}button:disabled{opacity:.55;cursor:wait}
.login{max-width:470px;margin:9vh auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin-top:16px}
.metric{background:#0c1628;border:1px solid var(--line);border-radius:13px;padding:15px}.metric strong{display:block;font-size:24px;margin-top:8px}.metric small{color:var(--muted)}
.row{display:flex;gap:10px;align-items:center}.row>*{flex:1}.gpu{padding:12px;border-top:1px solid var(--line)}.bar{height:7px;background:#26334d;border-radius:9px;overflow:hidden;margin-top:8px}.bar i{display:block;height:100%;background:var(--green)}
#chatlog{height:330px;overflow:auto;display:flex;flex-direction:column;gap:10px;padding:10px;background:#0b1425;border-radius:12px;margin:12px 0}
.msg{max-width:88%;padding:11px 13px;border-radius:12px;white-space:pre-wrap;overflow-wrap:anywhere}.user{align-self:flex-end;background:#214e49}.assistant{align-self:flex-start;background:#202d45}
.hidden{display:none!important}.error{color:#ff9d9d}.ok{color:var(--green)}.chatrow{display:flex;gap:9px}.chatrow textarea{min-height:48px;max-height:120px;resize:vertical}
@media(max-width:600px){main{padding:18px 12px}.chatrow{flex-direction:column}.chatrow button{min-height:46px}}
</style></head><body><main>
<header class="top"><div><h1>Qwen Ollama Control Center</h1><div class="sub">Kaggle GPU · Live inference · Private dashboard</div></div><span class="pill" id="connection">LOCKED</span></header>
<section class="panel login" id="login">
<h2>Dashboard sign in</h2><p class="muted">Enter the vLLM API key printed by the final Kaggle notebook cell. The key is verified server-side and is not saved in this browser.</p>
<form id="loginform"><input id="apikey" type="password" autocomplete="off" placeholder="Paste Kaggle Ollama API key" required><p id="loginerror" class="error"></p><button id="loginbtn" type="submit">Unlock dashboard</button></form>
</section>
<section id="app" class="hidden">
<div class="grid">
<div class="metric"><small>SERVER</small><strong id="server">—</strong><small>Ollama health</small></div>
<div class="metric"><small>MODEL</small><strong id="model" style="font-size:15px;overflow-wrap:anywhere">—</strong><small>Loaded model ID</small></div>
<div class="metric"><small>GPU COUNT</small><strong id="gpucount">—</strong><small>Visible NVIDIA GPUs</small></div>
<div class="metric"><small>OUTPUT TOKENS</small><strong id="tokens">—</strong><small>Latest chat response</small></div>
 <div class="metric"><small>LATEST OUTPUT SPEED</small><strong id="tps">Sampling…</strong><small>Measured from latest Ollama chat response</small></div>
<div class="metric"><small>LOADED MODELS</small><strong id="running">—</strong><small>Ollama model processes</small></div>
<div class="metric"><small>WAITING REQUESTS</small><strong id="waiting">—</strong><small>Queue metrics not exposed</small></div>
</div>
<section class="panel"><div class="top"><h2>GPU monitoring</h2><span class="muted" id="updated">Waiting for metrics…</span></div><div id="gpus"></div></section>
<section class="panel"><div class="top"><h2>Model chat</h2><span class="pill">Authenticated</span></div>
<div id="chatlog"><div class="msg assistant">Dashboard connected. Send a message to your Kaggle-hosted model.</div></div>
<form id="chatform" class="chatrow"><textarea id="prompt" placeholder="Message your Qwen model…" required></textarea><button id="send" type="submit">Send</button></form>
<p class="muted">Chat requests are sent through the authenticated server gateway. Your API key is never placed in chat requests from this page.</p>
</section>
</section></main>
<script>
let sessionToken=null;let chatHistory=[];
const $=id=>document.getElementById(id);
function message(role,text){const el=document.createElement('div');el.className='msg '+role;el.textContent=text;$('chatlog').appendChild(el);$('chatlog').scrollTop=$('chatlog').scrollHeight;return el}
async function api(path,body){const r=await fetch(path,{method:body?'POST':'GET',headers:{'Content-Type':'application/json','Authorization':'Bearer '+sessionToken},body:body?JSON.stringify(body):undefined,cache:'no-store'});const d=await r.json().catch(()=>({error:'Invalid server response'}));if(!r.ok)throw new Error(d.error||('HTTP '+r.status));return d}
$('loginform').addEventListener('submit',async e=>{e.preventDefault();$('loginbtn').disabled=true;$('loginerror').textContent='Checking key…';try{const r=await fetch('/dashboard/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:$('apikey').value})});const d=await r.json();if(!r.ok)throw new Error(d.error||'Invalid API key');sessionToken=d.token;$('apikey').value='';$('login').classList.add('hidden');$('app').classList.remove('hidden');$('connection').textContent='CONNECTED';$('connection').className='pill';await refresh();setInterval(refresh,5000)}catch(err){$('loginerror').textContent=err.message}finally{$('loginbtn').disabled=false}});
async function refresh(){try{const d=await api('/dashboard/status');$('server').textContent=d.server?'ONLINE':'OFFLINE';$('server').className=d.server?'ok':'error';$('model').textContent=(d.models||[]).join(', ')||'Not detected';$('gpucount').textContent=(d.gpus||[]).length;$('tokens').textContent=d.metrics?.output_tokens??'—';const tps=d.metrics?.output_tokens_per_second;$('tps').textContent=Number.isFinite(tps)?tps.toFixed(1)+' tok/s':'Sampling…';$('running').textContent=d.running_models?.length??'—';$('waiting').textContent='—';$('updated').textContent='Updated '+new Date().toLocaleTimeString();$('gpus').replaceChildren();(d.gpus||[]).forEach(g=>{const box=document.createElement('div');box.className='gpu';const total=g.memory_total_mib||0,used=g.memory_used_mib||0,pct=total?Math.min(100,used/total*100):0;box.innerHTML='';const name=document.createElement('strong');name.textContent='GPU '+g.index+' · '+g.name;const info=document.createElement('div');info.className='muted';info.textContent=used+' / '+total+' MiB VRAM · '+g.utilization_percent+'% utilization · '+(g.temperature_c??'—')+'°C';const bar=document.createElement('div');bar.className='bar';const fill=document.createElement('i');fill.style.width=pct+'%';bar.appendChild(fill);box.append(name,info,bar);$('gpus').appendChild(box)})}catch(err){$('updated').textContent='Monitoring error: '+err.message}}
$('chatform').addEventListener('submit',async e=>{e.preventDefault();const prompt=$('prompt').value.trim();if(!prompt)return;$('prompt').value='';message('user',prompt);const pending=message('assistant','Generating…');$('send').disabled=true;try{const d=await api('/dashboard/chat',{message:prompt,history:chatHistory});pending.textContent=d.response||'(No response)';chatHistory.push({role:'user',content:prompt},{role:'assistant',content:d.response||''});if(chatHistory.length>40)chatHistory=chatHistory.slice(-40)}catch(err){pending.textContent='Error: '+err.message;pending.className='msg assistant error'}finally{$('send').disabled=false}});
</script></body></html>"""


def _dashboard_login(api_key: str) -> str | None:
    """Verify the notebook API key and issue a short-lived, in-memory dashboard token."""
    expected = _read_key()
    if not isinstance(api_key, str) or not secrets.compare_digest(api_key, expected):
        return None
    token = secrets.token_urlsafe(32)
    _DASHBOARD_SESSIONS[token] = time.time() + _DASHBOARD_SESSION_TTL
    return token


def _dashboard_session_valid(token: str) -> bool:
    if not isinstance(token, str) or not token:
        return False
    expiry = _DASHBOARD_SESSIONS.get(token)
    if expiry is None:
        return False
    if expiry <= time.time():
        _DASHBOARD_SESSIONS.pop(token, None)
        return False
    return True


def _dashboard_status(api_port: int = 8000, session_token: str = "") -> dict[str, Any]:
    """Return real local hardware and vLLM metrics for an authenticated dashboard session."""
    import requests
    health = requests.get(f"http://127.0.0.1:{api_port}/health", timeout=8)
    auth = {"Authorization": "Bearer " + _read_key()}
    models_response = requests.get(f"http://127.0.0.1:{api_port}/v1/models", headers=auth, timeout=12)
    models = [row.get("id") for row in models_response.json().get("data", [])
              if isinstance(row, dict)] if models_response.ok else []
    try:
        metrics_result = read_vllm_metrics(api_port)
        metrics = metrics_result.get("metrics", {})
    except Exception:
        metrics = {}
    metrics["dashboard_generation_tokens_per_second"] = _dashboard_generation_tps(session_token, metrics)
    hardware = hardware_summary()
    return {"server": bool(health.ok and models), "models": models,
            "gpus": hardware.get("gpus", []), "metrics": metrics,
            "gpu_count": hardware.get("gpu_count", 0), "updated_at": time.time()}


def _dashboard_chat(message: str, api_port: int = 8000, model: str | None = None,
                    history: list[dict[str, str]] | None = None) -> str:
    """Run a chat completion without returning the API key to the browser."""
    import requests
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")
    if len(message) > 20000:
        raise ValueError("Message is too long (maximum 20,000 characters).")
    messages = []
    for item in (history or [])[-38:]:
        if (isinstance(item, dict) and item.get("role") in {"user", "assistant"}
                and isinstance(item.get("content"), str) and len(item["content"]) <= 20000):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})
    headers = {"Authorization": "Bearer " + _read_key(), "Content-Type": "application/json"}
    if not model:
        models = requests.get(f"http://127.0.0.1:{api_port}/v1/models", headers=headers, timeout=15)
        models.raise_for_status()
        available = [row.get("id") for row in models.json().get("data", []) if isinstance(row, dict)]
        if not available:
            raise RuntimeError("vLLM has not advertised a loaded model.")
        model = available[0]
    response = requests.post(
        f"http://127.0.0.1:{api_port}/v1/chat/completions", headers=headers,
        json={"model": model, "messages": messages,
              "max_tokens": 2048, "stream": False}, timeout=300,
    )
    if not response.ok:
        raise RuntimeError("vLLM chat failed: HTTP " + str(response.status_code) + " " + redact(response.text[:600]))
    choices = response.json().get("choices", [])
    answer = choices[0].get("message", {}).get("content", "") if choices else ""
    if not isinstance(answer, str) or not answer:
        raise RuntimeError("vLLM returned an empty chat response.")
    return answer

_PUBLIC_PROXY_SERVER = None
_PUBLIC_PROXY_PORT = None


def start_public_proxy(api_port: int = 8000, proxy_port: int | None = None) -> int:
    """Expose only /v1/* and /health to Cloudflare; block auxiliary unauthenticated vLLM routes."""
    global _PUBLIC_PROXY_SERVER, _PUBLIC_PROXY_PORT
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import requests

    requested_port = int(proxy_port if proxy_port is not None else api_port + 1)
    if _PUBLIC_PROXY_SERVER is not None:
        if _PUBLIC_PROXY_PORT == requested_port:
            return int(_PUBLIC_PROXY_PORT)
        _PUBLIC_PROXY_SERVER.shutdown()
        _PUBLIC_PROXY_SERVER.server_close()
        _PUBLIC_PROXY_SERVER = None
        _PUBLIC_PROXY_PORT = None

    class PublicAPIProxy(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _forward(self) -> None:
            from urllib.parse import urlsplit
            path = urlsplit(self.path).path
            body = None
            if self.command in {"POST", "PUT", "PATCH"}:
                length = int(self.headers.get("Content-Length", "0") or 0)
                body = self.rfile.read(length) if length else None

            def send_json(status: int, payload: dict[str, Any]) -> None:
                encoded = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(encoded)

            if path in {"/", "/dashboard"} and self.command in {"GET", "HEAD"}:
                page = _DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(page)
                return
            if path == "/dashboard/login" and self.command == "POST":
                try:
                    payload = json.loads(body or b"{}")
                    token = _dashboard_login(payload.get("api_key"))
                except Exception:
                    token = None
                if not token:
                    send_json(401, {"error": "Invalid API key."})
                else:
                    send_json(200, {"token": token, "expires_in": _DASHBOARD_SESSION_TTL})
                return
            if path in {"/dashboard/status", "/dashboard/chat"}:
                auth_header = self.headers.get("Authorization", "")
                session_token = auth_header[7:] if auth_header.startswith("Bearer ") else ""
                if not _dashboard_session_valid(session_token):
                    send_json(401, {"error": "Dashboard session expired or unauthorized. Sign in again."})
                    return
                try:
                    if path == "/dashboard/status" and self.command == "GET":
                        send_json(200, _dashboard_status(api_port, session_token=session_token))
                    elif path == "/dashboard/chat" and self.command == "POST":
                        payload = json.loads(body or b"{}")
                        answer = _dashboard_chat(payload.get("message", ""), api_port, history=payload.get("history"))
                        send_json(200, {"response": answer})
                    else:
                        send_json(405, {"error": "Method not allowed."})
                except Exception as exc:
                    send_json(502, {"error": redact(str(exc))[:800]})
                return
            if not _public_path_allowed(path):
                self.send_error(404, "Endpoint not exposed by public API gateway")
                return
            headers = {
                key: value for key, value in self.headers.items()
                if key.lower() not in {"host", "connection", "content-length", "transfer-encoding", "upgrade"}
            }
            headers["Accept-Encoding"] = "identity"
            upstream = None
            try:
                upstream = requests.request(
                    self.command, "http://127.0.0.1:" + str(api_port) + self.path,
                    headers=headers, data=body, stream=True, timeout=(10, None), allow_redirects=False,
                )
                self.send_response(upstream.status_code)
                for key, value in upstream.headers.items():
                    if key.lower() not in {"connection", "content-length", "transfer-encoding", "keep-alive", "upgrade"}:
                        self.send_header(key, value)
                self.send_header("Connection", "close")
                self.end_headers()
                for chunk in upstream.iter_content(chunk_size=64 * 1024):
                    if chunk:
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                try:
                    self.send_error(502, "Local vLLM upstream unavailable: " + str(exc)[:160])
                except Exception:
                    pass
            finally:
                if upstream is not None:
                    upstream.close()

        do_GET = _forward
        do_POST = _forward
        do_PUT = _forward
        do_PATCH = _forward
        do_DELETE = _forward
        do_OPTIONS = _forward
        do_HEAD = _forward

    server = ThreadingHTTPServer(("127.0.0.1", requested_port), PublicAPIProxy)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="vllm-public-api-proxy", daemon=True).start()
    _PUBLIC_PROXY_SERVER = server
    _PUBLIC_PROXY_PORT = server.server_address[1]
    log("Public API gateway listening on 127.0.0.1:" + str(_PUBLIC_PROXY_PORT)
        + "; dashboard, /v1/* and /health are exposed; dashboard data/chat require a session.")
    return int(_PUBLIC_PROXY_PORT)


def start_quick_tunnel(existing_url: str | None = None, log_path: Path | None = None,
                      api_port: int = 8000, proxy_port: int | None = None,
                      timeout_seconds: int = 180) -> str:
    """Start a Quick Tunnel over HTTP/2/IPv4 and require a public HTTPS health check."""
    global _CLOUDFLARED_PROCESS
    import requests
    if timeout_seconds < 10:
        raise ValueError("Cloudflare tunnel timeout must be at least 10 seconds.")
    if not requests.get(f"http://127.0.0.1:{api_port}/health", timeout=8).ok:
        raise RuntimeError("Local vLLM health check failed; refusing to expose the server.")
    gateway_port = start_public_proxy(api_port, proxy_port)
    gateway_url = f"http://127.0.0.1:{gateway_port}"
    if not requests.get(gateway_url + "/health", timeout=8).ok:
        raise RuntimeError("Local public-API gateway health check failed; Cloudflare was not started.")
    if existing_url:
        if requests.get(existing_url.rstrip("/") + "/health", timeout=12).ok:
            return existing_url.rstrip("/")
        raise RuntimeError("Supplied Cloudflare URL is not reachable.")
    install_cloudflared_if_missing()
    log_path = log_path or (WORKING / "cloudflared.log")
    if log_path.exists():
        previous = _extract_tunnel_url(log_path.read_text(encoding="utf-8", errors="replace"))
        try:
            if previous and requests.get(previous + "/health", timeout=8).ok:
                log("Reusing verified Cloudflare URL from the existing log.")
                return previous
        except Exception:
            pass
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate",
               "--protocol", "http2", "--edge-ip-version", "4", "--url", gateway_url]
    with log_path.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True, text=True)
    _CLOUDFLARED_PROCESS = process
    deadline = time.monotonic() + timeout_seconds
    last_url = None
    while time.monotonic() < deadline:
        time.sleep(min(2, max(0.1, deadline - time.monotonic())))
        if process.poll() is not None:
            details = log_path.read_text(encoding="utf-8", errors="replace")[-5000:]
            _CLOUDFLARED_PROCESS = None
            raise RuntimeError("cloudflared exited before the public health check. Recent log:\n" + redact(details))
        details = log_path.read_text(encoding="utf-8", errors="replace")
        url = _extract_tunnel_url(details)
        if url:
            last_url = url
            try:
                response = requests.get(url + "/health", timeout=10)
                if response.ok:
                    log("Cloudflare Quick Tunnel connectivity verified over HTTP/2/IPv4.")
                    return url
            except Exception:
                pass
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    _CLOUDFLARED_PROCESS = None
    details = log_path.read_text(encoding="utf-8", errors="replace")[-5000:] if log_path.exists() else ""
    raise RuntimeError(
        "Cloudflare Quick Tunnel did not pass its public HTTPS health check within "
        f"{timeout_seconds}s. Last URL: {last_url or 'not assigned'}. "
        "Check Kaggle Internet access, DNS/egress restrictions and the cloudflared log:\n" + redact(details)
    )

def verify_public_endpoint(public_url: str, expected_model: str | None = None) -> dict[str, Any]:
    import requests
    base, key = public_url.rstrip("/"), _read_key()
    unauth = requests.get(base + "/v1/models", timeout=20)
    if unauth.status_code not in (401, 403):
        raise RuntimeError("Unauthenticated /v1/models returned HTTP " + str(unauth.status_code) + "; stop using this tunnel.")
    headers = {"Authorization": "Bearer " + key}
    response = requests.get(base + "/v1/models", headers=headers, timeout=30)
    if not response.ok:
        raise RuntimeError("Authenticated /v1/models failed: HTTP " + str(response.status_code) + ": " + redact(response.text[:1000]))
    available = [x.get("id") for x in response.json().get("data", []) if isinstance(x, dict)]
    model_id = expected_model or (available[0] if available else None)
    if not model_id or model_id not in available:
        raise RuntimeError("Expected model ID not advertised by vLLM: " + str(available))
    for blocked_path in ("/invocations", "/metrics", "/docs"):
        blocked = requests.get(base + blocked_path, timeout=15)
        if blocked.status_code != 404:
            raise RuntimeError("Public gateway unexpectedly exposes " + blocked_path
                               + " (HTTP " + str(blocked.status_code) + ").")
    chat = requests.post(base + "/v1/chat/completions", headers={**headers, "Content-Type": "application/json"},
                         json={"model": model_id, "messages": [{"role": "user", "content": "Reply exactly: vLLM inference verified."}],
                               "max_tokens": 24, "stream": False}, timeout=240)
    if not chat.ok:
        raise RuntimeError("Authenticated chat test failed: HTTP " + str(chat.status_code) + ": " + redact(chat.text[:1500]))
    choices = chat.json().get("choices", [])
    answer = choices[0].get("message", {}).get("content", "") if choices else ""
    if not answer:
        raise RuntimeError("Authenticated chat completion returned no generated response.")
    print("Authenticated inference response:", str(answer)[:500])
    print("OpenAI-compatible base URL:", base + "/v1")
    return {"model_id": model_id, "url": base, "unauthenticated_status": unauth.status_code,
            "authenticated_status": chat.status_code, "generated_response": str(answer)[:500]}


def server_matches_configuration(model_id: str, model_path: Path, tensor_parallel_size: int,
                                 api_port: int, api_key: str) -> bool:
    """Return True only when a loaded, authenticated vLLM process matches model/TP/port."""
    import requests
    try:
        if not requests.get(f"http://127.0.0.1:{api_port}/health", timeout=3).ok:
            return False
        models = requests.get(f"http://127.0.0.1:{api_port}/v1/models",
                              headers={"Authorization": "Bearer " + api_key}, timeout=5)
        ids = [x.get("id") for x in models.json().get("data", [])] if models.ok else []
        if model_id not in ids:
            return False
        ps = subprocess.run(["ps", "-eo", "args"], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=5, check=False)
        expected = f"--tensor-parallel-size {tensor_parallel_size}"
        return any("vllm serve" in line and str(model_path) in line and expected in line
                   and f"--port {api_port}" in line for line in ps.stdout.splitlines())
    except Exception:
        return False


def verify_tensor_parallel_participation(gpu_ids: list[int], minimum_memory_mib: int = 1024) -> dict[str, Any]:
    """Confirm each selected GPU has a model allocation after an authenticated generation."""
    inventory = {gpu["index"]: gpu for gpu in _gpu_inventory()}
    missing = [index for index in gpu_ids if index not in inventory]
    if missing:
        raise RuntimeError("Selected GPU(s) disappeared after launch: " + str(missing))
    underused = [index for index in gpu_ids if inventory[index]["memory_used_mib"] < minimum_memory_mib]
    if underused:
        raise RuntimeError("Tensor-parallel participation could not be confirmed on GPU(s): " + str(underused))
    result = {str(index): {"name": inventory[index]["name"],
                           "memory_used_mib": inventory[index]["memory_used_mib"],
                           "utilization_percent": inventory[index]["utilization_percent"]}
              for index in gpu_ids}
    log("Tensor-parallel GPU allocations verified: " + json.dumps(result))
    return result


def read_vllm_metrics(api_port: int = 8000) -> dict[str, Any]:
    """Read actual Prometheus metrics; unavailable metrics are omitted, not fabricated as zero."""
    import requests
    response = requests.get(f"http://127.0.0.1:{api_port}/metrics",
                            headers={"Authorization": "Bearer " + _read_key()}, timeout=10)
    if not response.ok:
        raise RuntimeError("vLLM /metrics returned HTTP " + str(response.status_code))
    wanted = ("prompt_tokens_total", "generation_tokens_total", "request_success_total",
              "time_to_first_token_seconds_sum", "time_to_first_token_seconds_count",
              "request_latency_seconds_sum", "request_latency_seconds_count",
              "time_per_output_token_seconds_sum", "time_per_output_token_seconds_count", "kv_cache_usage_perc",
              "num_requests_running", "num_requests_waiting")
    metrics: dict[str, Any] = {}
    for line in response.text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = re.match(r"([^ {]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+)", line)
        if not match:
            continue
        name, raw = match.groups()
        if any(name.endswith(suffix) for suffix in wanted):
            try:
                metrics[name] = float(raw)
            except ValueError:
                pass
    return {"available": bool(metrics), "metrics": metrics, "source": "/metrics"}

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_dataset_metadata(stage: Path, username: str, slug: str, title: str, description: str) -> None:
    metadata = {"title": title, "id": username + "/" + slug,
                "licenses": [{"name": "other"}],
                "description": description + " Components/model files retain upstream terms. Private by default."}
    (stage / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def _upload_create_or_version(stage: Path, username: str, slug: str,
                              env: dict[str, str], message: str) -> None:
    cmd = ["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "skip"]
    log("Uploading dataset files to Kaggle. Progress output will stream below; large uploads may take several minutes.")
    result = run_streaming(
        cmd, timeout=7200, env=env, check=False,
        heartbeat_interval=30, heartbeat_label="Kaggle dataset upload",
    )
    output = redact(result.stdout or "")
    lower = output.lower()

    # Some Kaggle CLI versions can print a slug-conflict error but still exit zero.
    slug_conflict = (
        "already in use by a dataset" in lower
        or ("requested slug" in lower and "already" in lower)
        or "duplicate slug" in lower
        or "slug is already taken" in lower
        or "dataset already exists" in lower
    )
    if result.returncode == 0 and not slug_conflict:
        log("Upload submitted for " + username + "/" + slug + ". Check Kaggle's processing status.")
        return

    if not slug_conflict:
        raise RuntimeError(
            "Kaggle dataset creation failed (exit " + str(result.returncode) + "): "
            + output[-4000:]
        )

    log("Dataset slug already exists; uploading a new private dataset version instead.")
    version = run_streaming(
        ["kaggle", "datasets", "version", "-p", str(stage), "-m", message, "--dir-mode", "skip"],
        timeout=7200, env=env, check=False,
        heartbeat_interval=30, heartbeat_label="Kaggle dataset version upload",
    )
    version_output = redact(version.stdout or "")
    if version.returncode:
        raise RuntimeError("Kaggle dataset version failed: " + version_output[-4000:])
    version_lower = version_output.lower()
    if "error" in version_lower and not any(
        success in version_lower for success in ("upload successful", "version created", "version updated")
    ):
        raise RuntimeError("Kaggle reported an error while creating the dataset version: " + version_output[-4000:])
    log("New version upload submitted for " + username + "/" + slug + ". Wait for Kaggle processing to finish.")

def _clean_stage(stage: Path) -> None:
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)


def upload_model_cache(data_dir: Path, username: str, slug: str, family: str, variant: str,
                       env: dict[str, str], license_confirmed: bool, force: bool = False) -> bool:
    model_id = family
    if not license_confirmed:
        log("Model upload skipped; confirm model license and private-storage permission first.")
        return False
    if not _cached_model_path(data_dir):
        raise RuntimeError("No complete Hugging Face checkpoint found at " + str(data_dir))
    files = sorted(p for p in data_dir.rglob("*") if p.is_file()
                   and ".cache" not in p.parts and not p.name.endswith(".part"))
    if not files:
        raise RuntimeError("No model snapshot files found.")
    stage = WORKING / "vllm-model-dataset-stage"
    _clean_stage(stage)
    entries = []
    for number, path in enumerate(files, 1):
        relative = path.relative_to(data_dir).as_posix()
        name = f"{number:05d}__" + re.sub(r"[^A-Za-z0-9._-]+", "__", relative.replace("/", "__"))
        (stage / name).symlink_to(path.resolve())
        entries.append({"dataset_name": name, "relative_path": relative,
                        "size": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {"format": MODEL_CACHE_FORMAT, "model_id": model_id, "revision": variant or "main",
                "files": entries, "total_bytes": sum(x["size"] for x in entries)}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_dataset_metadata(stage, username, slug, "Private vLLM Hugging Face Model Cache",
                            "Private Hugging Face checkpoint cache for " + model_id + "; keep private.")
    attached = find_attached_dataset(username, slug, "manifest.json")
    if attached and not force:
        try:
            existing = json.loads((attached / "manifest.json").read_text(encoding="utf-8"))
            if existing == manifest:
                log("Model cache manifest and file hashes match; skipping duplicate upload.")
                return False
        except Exception:
            pass
    log(f"Preparing {len(entries)} files ({manifest['total_bytes']/(1024**3):.2f} GiB) for private upload.")
    _upload_create_or_version(stage, username, slug, env, "Update vLLM model cache: " + model_id)
    return True

def upload_runtime_cache(username: str, slug: str, env: dict[str, str], force: bool = False) -> bool:
    """Save portable runtime metadata separately from model weights."""
    try:
        import torch
        torch_version, cuda_version = torch.__version__, torch.version.cuda
    except Exception:
        torch_version, cuda_version = None, None
    try:
        vllm_version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        vllm_version = None
    cloudflared_cmd = shutil.which("cloudflared")
    cloudflared_version = None
    if cloudflared_cmd:
        v = subprocess.run([cloudflared_cmd, "--version"], text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=30, check=False)
        cloudflared_version = (v.stdout or "").strip()
    meta = {"format": RUNTIME_CACHE_FORMAT, "python": platform.python_version(), "machine": platform.machine(),
            "torch": torch_version, "cuda": cuda_version, "vllm": vllm_version,
            "gpu_names": _gpu_names(), "cloudflared_version": cloudflared_version}
    stage = WORKING / "vllm-runtime-dataset-stage"
    _clean_stage(stage)
    (stage / "runtime-manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if cloudflared_cmd:
        shutil.copy2(Path(cloudflared_cmd).resolve(), stage / "cloudflared")
        (stage / "cloudflared").chmod(0o755)
    _write_dataset_metadata(stage, username, slug, "Private vLLM Environment Cache",
                            "Environment metadata and optional cloudflared binary; vLLM wheels are rebuilt for each CUDA runtime.")
    attached = find_attached_dataset(username, slug, "runtime-manifest.json")
    if attached and not force:
        try:
            old = json.loads((attached / "runtime-manifest.json").read_text(encoding="utf-8"))
            if old == meta:
                log("Environment cache matches; skipping duplicate upload.")
                return False
        except Exception:
            pass
    _upload_create_or_version(stage, username, slug, env, "Update vLLM environment cache")
    return True

def opencode_config_snippet(public_url: str, model_id: str,
                            provider_package: str = "@opencode/ai/providers/openai-compatible") -> str:
    """Generate the current OpenCode custom-provider schema with a stable model alias."""
    model_alias = "qwen3-8-27b-awq-int4"
    provider = {
        "name": "Kaggle vLLM",
        "package": provider_package,
        "settings": {
            "baseURL": public_url.rstrip("/") + "/v1",
            "apiKey": "{env:VLLM_API_KEY}",
        },
        "models": {
            model_alias: {
                "name": "Qwen3.8 27B AWQ INT4",
                "modelID": model_id,
                "capabilities": {"tools": True, "input": ["text"], "output": ["text"]},
                "limit": {"context": 8192, "output": 4096},
            }
        },
    }
    return json.dumps({
        "$schema": "https://opencode.ai/config.json",
        "model": "vllm-kaggle/" + model_alias,
        "providers": {"vllm-kaggle": provider},
    }, indent=2)




# ---------------------------------------------------------------------------
# Ollama engine (structure-preserving migration layer)
# The original notebook-facing helpers above are retained for compatibility;
# the notebook uses only these Ollama entry points after this migration.
# ---------------------------------------------------------------------------
OLLAMA_PORT = 11434
OLLAMA_HOST = "127.0.0.1"
OLLAMA_MODELS_DIR = WORKING / "ollama-model-store"
OLLAMA_LOG = WORKING / "ollama-server.log"
OLLAMA_SOURCE_MODEL = "qwen3.6:35b-a3b-coding"
OLLAMA_MODEL_ALIAS = "qwen3.6-35b-coding-64k"
OLLAMA_CONTEXT = 65536
_OLLAMA_PROCESS = None
_OLLAMA_LAST_GENERATION: dict[str, Any] = {}


def install_ollama_if_missing(env: dict[str, str] | None = None) -> str:
    """Install the official Ollama Linux runtime without replacing Kaggle PyTorch."""
    binary = shutil.which("ollama")
    if not binary:
        run_streaming(["bash", "-lc", "curl -fsSL https://ollama.com/install.sh | sh"],
                      timeout=1800, env=env, heartbeat_interval=30,
                      heartbeat_label="Official Ollama installation")
        binary = shutil.which("ollama")
    if not binary:
        raise RuntimeError("Official Ollama installer completed but the ollama binary is unavailable.")
    version = run_command([binary, "--version"], timeout=30, env=env).stdout.strip()
    if not version:
        raise RuntimeError("Could not verify the installed Ollama version.")
    log("Verified " + version)
    return version


def start_ollama_server(models_dir: Path | None = None, port: int = OLLAMA_PORT) -> str:
    """Start Ollama bound to loopback only; the public tunnel never targets this port."""
    global _OLLAMA_PROCESS
    models_dir = Path(models_dir or OLLAMA_MODELS_DIR)
    models_dir.mkdir(parents=True, exist_ok=True)
    if not 1 <= int(port) <= 65535:
        raise ValueError("OLLAMA_PORT must be between 1 and 65535.")
    env = os.environ.copy()
    env.update({"OLLAMA_HOST": f"{OLLAMA_HOST}:{port}", "OLLAMA_MODELS": str(models_dir),
                "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"})
    try:
        import requests
        if requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags", timeout=2).ok:
            # Never silently reuse a daemon attached to a different model-store directory.
            process_list=subprocess.run(["ps","-eo","pid,args"],text=True,stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,timeout=5,check=False)
            daemon_pid=None
            for line in (process_list.stdout or "").splitlines()[1:]:
                fields=line.strip().split(None,1)
                if len(fields)==2 and fields[1].strip().endswith("ollama serve"):
                    daemon_pid=int(fields[0]);break
            configured=None
            configured_host=None
            if daemon_pid:
                try:
                    raw=Path(f"/proc/{daemon_pid}/environ").read_bytes().split(b"\0")
                    configured=next((x.split(b"=",1)[1].decode() for x in raw if x.startswith(b"OLLAMA_MODELS=")),None)
                    configured_host=next((x.split(b"=",1)[1].decode() for x in raw if x.startswith(b"OLLAMA_HOST=")),None)
                except Exception:pass
            if not daemon_pid or not configured:
                raise RuntimeError("An Ollama server already responds on this port, but its model-store path cannot be verified. Stop it explicitly before retrying.")
            if Path(configured).resolve()!=models_dir.resolve():
                raise RuntimeError("An Ollama daemon is already using a different OLLAMA_MODELS directory: "+configured)
            if configured_host and not configured_host.startswith(("127.0.0.1:","localhost:")):
                raise RuntimeError("Existing Ollama daemon is not loopback-only: "+configured_host)
            log("Reusing existing loopback Ollama server with the configured model store.")
            os.environ.update({k: v for k, v in env.items() if k.startswith("OLLAMA_")})
            return "reused existing Ollama server"
    except RuntimeError:
        raise
    except Exception:
        pass
    OLLAMA_LOG.parent.mkdir(parents=True, exist_ok=True)
    with OLLAMA_LOG.open("w", encoding="utf-8") as output:
        _OLLAMA_PROCESS = subprocess.Popen(
            [shutil.which("ollama") or "ollama", "serve"], stdout=output, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=env, start_new_session=True, text=True)
    os.environ.update({k: v for k, v in env.items() if k.startswith("OLLAMA_")})
    log(f"Started Ollama PID {_OLLAMA_PROCESS.pid} on {OLLAMA_HOST}:{port}; model store {models_dir}")
    return str(OLLAMA_LOG)


def wait_ollama_health(timeout_seconds: int = 900, port: int = OLLAMA_PORT) -> dict[str, Any]:
    import requests
    base = f"http://{OLLAMA_HOST}:{port}"
    deadline, last = time.monotonic() + timeout_seconds, "no response"
    while time.monotonic() < deadline:
        if _OLLAMA_PROCESS is not None and _OLLAMA_PROCESS.poll() is not None:
            tail = OLLAMA_LOG.read_text(encoding="utf-8", errors="replace")[-4000:] if OLLAMA_LOG.exists() else ""
            raise RuntimeError("Ollama exited during startup. Recent logs:\n" + redact(tail))
        try:
            response = requests.get(base + "/api/tags", timeout=5)
            if response.ok:
                return {"status": "ok", "loaded": True, "models": response.json().get("models", [])}
            last = f"HTTP {response.status_code}"
        except Exception as exc:
            last = str(exc)
        time.sleep(3)
    raise TimeoutError("Ollama did not become healthy: " + last)


def pull_ollama_model(model: str = OLLAMA_SOURCE_MODEL, models_dir: Path | None = None) -> dict[str, Any]:
    if not model or ":" not in model:
        raise ValueError("Use the exact Ollama model tag, including its tag suffix.")
    models_dir = Path(models_dir or OLLAMA_MODELS_DIR)
    env = os.environ.copy()
    env.update({"OLLAMA_HOST": f"{OLLAMA_HOST}:{OLLAMA_PORT}", "OLLAMA_MODELS": str(models_dir)})
    run_streaming(["ollama", "pull", model], timeout=7200, env=env,
                  heartbeat_interval=30, heartbeat_label="Ollama model pull",
                  progress_paths=[models_dir])
    import requests
    response = requests.post(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/show",
                             json={"name": model}, timeout=60)
    response.raise_for_status()
    details = response.json()
    return {"model": model, "details": details, "model_store": str(models_dir)}


def create_ollama_64k_model(source_model: str = OLLAMA_SOURCE_MODEL,
                            alias: str = OLLAMA_MODEL_ALIAS,
                            context: int = OLLAMA_CONTEXT) -> dict[str, Any]:
    if context != OLLAMA_CONTEXT:
        raise ValueError("This launcher is pinned to the requested 65,536-token context.")
    modelfile = WORKING / "Modelfile.qwen35b-64k"
    modelfile.write_text(
        f"FROM {source_model}\nPARAMETER num_ctx {context}\nPARAMETER num_predict 4096\n",
        encoding="utf-8")
    run_command(["ollama", "create", alias, "-f", str(modelfile)], timeout=1800)
    import requests
    response = requests.post(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/show",
                             json={"name": alias}, timeout=60)
    response.raise_for_status()
    details = response.json()
    parameters = str(details.get("parameters", ""))
    info = details.get("model_info", {})
    native = [int(v) for k, v in info.items() if str(k).endswith("context_length")
              and isinstance(v, (int, float))]
    if "num_ctx 65536" not in parameters.replace("=", " "):
        raise RuntimeError("Ollama /api/show did not confirm PARAMETER num_ctx 65536.")
    if native and max(native) < context:
        raise RuntimeError(f"Model native context {max(native)} is below requested {context}.")
    return {"model": alias, "context": context, "native_context_metadata": native or "not exposed",
            "parameters": parameters, "verified_num_ctx": True}


def ollama_gpu_preflight(model_size_gb: float = 23.0) -> dict[str, Any]:
    """Check the real GPU inventory; do not treat aggregate VRAM as guaranteed usable memory."""
    inventory = _gpu_inventory()
    if len(inventory) < 2:
        raise RuntimeError("Dual-GPU request requires at least two visible NVIDIA GPUs.")
    if not all("T4" in gpu["name"] for gpu in inventory[:2]):
        raise RuntimeError("This configuration targets dual NVIDIA T4 GPUs; detected first devices: "
                           + str([gpu["name"] for gpu in inventory[:2]]))
    if any(gpu.get("memory_total_mib", 0) < 14000 for gpu in inventory[:2]):
        raise RuntimeError("Each selected GPU must expose approximately 14 GiB or more VRAM.")
    free = [gpu.get("memory_free_mib", gpu["memory_total_mib"]) for gpu in inventory[:2]]
    log("Ollama uses automatic layer placement, not vLLM tensor parallelism. GPU placement will be verified after generation.")
    return {"engine": "Ollama", "visible_gpu_count": len(inventory),
            "gpu_names": [x["name"] for x in inventory], "first_two_free_mib": free,
            "model_size_estimate_gb": model_size_gb, "placement": "automatic; runtime verification required"}


def verify_ollama_gpu_allocation(minimum_memory_mib: int = 256) -> dict[str, Any]:
    """Verify the Ollama runner has a compute allocation on each of the first two GPUs."""
    import requests
    ps = requests.get(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/ps", timeout=15)
    ps.raise_for_status()
    running = ps.json().get("models", [])
    if not running:
        raise RuntimeError("Ollama /api/ps reports no loaded model; run an inference first.")
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory", "--format=csv,noheader,nounits"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, check=False)
    if result.returncode:
        raise RuntimeError("Could not inspect NVIDIA compute-process allocations: " + redact(result.stderr))
    uuid_result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, check=False)
    mapping = {}
    for line in (uuid_result.stdout or "").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2:
            mapping[parts[1]] = int(parts[0])
    ps_result=subprocess.run(["ps","-eo","pid,args"],text=True,stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,timeout=10,check=False)
    runner_pids=set()
    for line in (ps_result.stdout or "").splitlines()[1:]:
        fields=line.strip().split(None,1)
        if len(fields)==2 and "ollama runner" in fields[1].lower():
            try:runner_pids.add(int(fields[0]))
            except ValueError:pass
    allocations = {}
    for line in (result.stdout or "").splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3:
            try:
                pid, idx, used = int(parts[0]), mapping.get(parts[1]), int(float(parts[2]))
                if idx is not None and pid in runner_pids:
                    allocations[idx] = max(allocations.get(idx, 0), used)
            except ValueError:
                pass
    checked = {str(i): allocations.get(i, 0) for i in range(2)}
    if any(value < minimum_memory_mib for value in checked.values()):
        raise RuntimeError("Dual-GPU Ollama allocation is UNVERIFIED; per-GPU runner allocations: " + str(checked))
    return {"status": "verified", "per_gpu_used_memory_mib": checked, "loaded_models": running}


def restore_ollama_model_cache(owner: str, slug: str, model_store: Path) -> bool:
    ds = find_attached_dataset(owner, slug, "ollama-cache-manifest.json")
    if not ds:
        log("No Ollama model-store dataset attached; Ollama will pull the exact model tag.")
        return False
    manifest = json.loads((ds / "ollama-cache-manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "ollama.model-store.v1":
        log("Attached model cache is not an Ollama model store; refusing to treat it as one.")
        return False
    if manifest.get("model") != OLLAMA_SOURCE_MODEL:
        raise RuntimeError("Attached Ollama cache belongs to a different source model tag.")
    files = manifest.get("files", [])
    if not files:
        raise RuntimeError("Ollama model-store manifest is empty.")
    for item in files:
        rel = PurePosixPath(item["relative_path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise RuntimeError("Unsafe Ollama cache path: " + str(rel))
        src, dst = ds / item["dataset_name"], model_store.joinpath(*rel.parts)
        if not src.is_file() or src.stat().st_size != int(item["size"]) or _sha256(src) != item["sha256"]:
            raise RuntimeError("Ollama model-store file failed integrity validation: " + item["dataset_name"])
        _copy_verified(src, dst)
    log("Ollama model store restored and SHA-256 verified.")
    return True


def upload_ollama_model_cache(model_store: Path, username: str, slug: str,
                              env: dict[str, str], license_confirmed: bool,
                              force: bool = False) -> bool:
    if not license_confirmed:
        log("Ollama model-store upload skipped; confirm upstream model license and private storage first.")
        return False
    if not (model_store / "manifests").is_dir() or not (model_store / "blobs").is_dir():
        raise RuntimeError("OLLAMA_MODELS must contain both manifests/ and blobs/ directories.")
    files = sorted(p for p in model_store.rglob("*") if p.is_file() and not p.is_symlink())
    stage = WORKING / "ollama-model-dataset-stage"
    _clean_stage(stage)
    entries = []
    for number, path in enumerate(files, 1):
        relative = path.relative_to(model_store).as_posix()
        name = f"{number:05d}__" + re.sub(r"[^A-Za-z0-9._-]+", "__", relative.replace("/", "__"))
        (stage / name).symlink_to(path.resolve())
        entries.append({"dataset_name": name, "relative_path": relative,
                        "size": path.stat().st_size, "sha256": _sha256(path)})
    manifest = {"format": "ollama.model-store.v1", "model": OLLAMA_SOURCE_MODEL,
                "files": entries, "total_bytes": sum(x["size"] for x in entries)}
    (stage / "ollama-cache-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_dataset_metadata(stage, username, slug, "Private Ollama Model Store",
                            "Private Ollama manifests and content-addressed blobs; keep private.")
    _upload_create_or_version(stage, username, slug, env, "Update Ollama model store: " + OLLAMA_SOURCE_MODEL)
    return True


def ollama_openai_gateway(ollama_port: int = OLLAMA_PORT, gateway_port: int = 8000) -> int:
    """Authenticated OpenAI-compatible gateway; strips the bearer token before Ollama."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import urlsplit
    import requests
    global _PUBLIC_PROXY_SERVER, _PUBLIC_PROXY_PORT
    if _PUBLIC_PROXY_SERVER is not None:
        _PUBLIC_PROXY_SERVER.shutdown()
        _PUBLIC_PROXY_SERVER.server_close()
        _PUBLIC_PROXY_SERVER = None
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        def log_message(self, fmt: str, *args: Any) -> None: return
        def _json(self, status: int, data: dict[str, Any]) -> None:
            raw = json.dumps(data).encode()
            self.send_response(status); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw))); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(raw)
        def _handle(self) -> None:
            path = urlsplit(self.path).path
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length else None
            if path == "/health" and self.command in {"GET", "HEAD"}:
                try:
                    r=requests.get(f"http://{OLLAMA_HOST}:{ollama_port}/api/tags",timeout=5)
                    self._json(200 if r.ok else 503,{"status":"ok" if r.ok else "unavailable","engine":"ollama"})
                except Exception as exc: self._json(503,{"status":"unavailable","error":str(exc)[:200]})
                return
            if path in {"/","/dashboard"} and self.command in {"GET","HEAD"}:
                page=_DASHBOARD_HTML.replace("vLLM","Ollama").replace("VLLM","OLLAMA").encode()
                self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8")
                self.send_header("Content-Length",str(len(page)));self.send_header("Cache-Control","no-store");self.end_headers()
                if self.command!="HEAD": self.wfile.write(page)
                return
            if path == "/dashboard/login" and self.command == "POST":
                try: token=_dashboard_login(json.loads(body or b"{}").get("api_key"))
                except Exception: token=None
                self._json(200,{"token":token,"expires_in":_DASHBOARD_SESSION_TTL} if token else {"error":"Invalid API key."})
                return
            if path in {"/dashboard/status","/dashboard/chat"}:
                h=self.headers.get("Authorization",""); token=h[7:] if h.startswith("Bearer ") else ""
                if not _dashboard_session_valid(token): self._json(401,{"error":"Dashboard session expired or unauthorized."});return
                try:
                    if path=="/dashboard/status" and self.command=="GET": self._json(200,ollama_dashboard_status(ollama_port,token))
                    elif path=="/dashboard/chat" and self.command=="POST":
                        p=json.loads(body or b"{}"); answer=ollama_dashboard_chat(p.get("message",""),ollama_port,p.get("history"))
                        self._json(200,{"response":answer,"metrics":_OLLAMA_LAST_GENERATION})
                    else:self._json(405,{"error":"Method not allowed."})
                except Exception as exc:self._json(502,{"error":redact(str(exc))[:600]})
                return
            if not path.startswith("/v1/"):
                self.send_error(404);return
            auth=self.headers.get("Authorization","")
            expected=_read_key()
            supplied=auth[7:] if auth.startswith("Bearer ") else ""
            if not supplied or not secrets.compare_digest(supplied,expected):
                self._json(401,{"error":{"message":"Unauthorized","type":"authentication_error"}});return
            if path not in {"/v1/models","/v1/chat/completions","/v1/completions","/v1/embeddings"}:
                self.send_error(404);return
            headers={k:v for k,v in self.headers.items() if k.lower() not in {"host","authorization","connection","content-length","transfer-encoding"}}
            headers["Accept-Encoding"]="identity"
            try:
                upstream=requests.request(self.command,f"http://{OLLAMA_HOST}:{ollama_port}{self.path}",
                    headers=headers,data=body,stream=True,timeout=(10,None),allow_redirects=False)
                self.send_response(upstream.status_code)
                for k,v in upstream.headers.items():
                    if k.lower() not in {"connection","content-length","transfer-encoding","keep-alive"}:self.send_header(k,v)
                self.send_header("Connection","close");self.end_headers()
                for chunk in upstream.iter_content(65536):
                    if chunk:self.wfile.write(chunk);self.wfile.flush()
                upstream.close()
            except Exception as exc:
                self._json(502,{"error":{"message":"Ollama upstream unavailable: "+str(exc)[:160]}})
        do_GET=_handle;do_POST=_handle;do_HEAD=_handle
    server=ThreadingHTTPServer(("127.0.0.1",int(gateway_port)),Handler);server.daemon_threads=True
    threading.Thread(target=server.serve_forever,name="ollama-auth-gateway",daemon=True).start()
    _PUBLIC_PROXY_SERVER=server;_PUBLIC_PROXY_PORT=server.server_address[1]
    log(f"Authenticated Ollama gateway listening on 127.0.0.1:{_PUBLIC_PROXY_PORT}; upstream remains loopback-only.")
    return int(_PUBLIC_PROXY_PORT)


def launch_ollama(model: str = OLLAMA_MODEL_ALIAS, gateway_port: int = 8000) -> str:
    import requests
    tags=requests.get(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/tags",timeout=10)
    tags.raise_for_status()
    names=[x.get("name") for x in tags.json().get("models",[])]
    if model not in names and not any(x and x.split(":")[0]==model for x in names):
        raise RuntimeError("Required Ollama model is not installed: "+model)
    return str(ollama_openai_gateway(OLLAMA_PORT,gateway_port))


def verify_ollama_gateway(gateway_port: int = 8000, expected_model: str = OLLAMA_MODEL_ALIAS) -> dict[str, Any]:
    import requests
    base=f"http://127.0.0.1:{gateway_port}"
    unauth=requests.get(base+"/v1/models",timeout=10)
    if unauth.status_code not in (401,403):raise RuntimeError("Gateway failed to reject unauthenticated /v1/models.")
    headers={"Authorization":"Bearer "+_read_key()}
    models=requests.get(base+"/v1/models",headers=headers,timeout=20);models.raise_for_status()
    ids=[x.get("id") for x in models.json().get("data",[]) if isinstance(x,dict)]
    matched=next((item for item in ids if item==expected_model or item==expected_model+":latest"),None)
    if not matched:raise RuntimeError("Expected model not advertised: "+str(ids))
    return {"unauthenticated_status":unauth.status_code,"authenticated_status":models.status_code,"models":ids}


def ollama_dashboard_chat(message: str, port: int = OLLAMA_PORT,
                          history: list[dict[str,str]] | None = None) -> str:
    import requests
    if not isinstance(message,str) or not message.strip():raise ValueError("Message cannot be empty.")
    messages=[]
    for item in (history or [])[-38:]:
        if isinstance(item,dict) and item.get("role") in {"user","assistant"} and isinstance(item.get("content"),str):
            messages.append({"role":item["role"],"content":item["content"]})
    messages.append({"role":"user","content":message})
    payload={"model":OLLAMA_MODEL_ALIAS,"messages":messages,"stream":False,
             "options":{"num_ctx":OLLAMA_CONTEXT,"num_predict":2048}}
    response=requests.post(f"http://{OLLAMA_HOST}:{port}/api/chat",json=payload,timeout=600)
    response.raise_for_status();data=response.json()
    answer=data.get("message",{}).get("content","")
    if not answer:raise RuntimeError("Ollama returned an empty response.")
    eval_count=data.get("eval_count");eval_ns=data.get("eval_duration")
    prompt_count=data.get("prompt_eval_count");prompt_ns=data.get("prompt_eval_duration")
    _OLLAMA_LAST_GENERATION.clear()
    _OLLAMA_LAST_GENERATION.update({
        "output_tokens":eval_count,
        "output_tokens_per_second":round(eval_count/(eval_ns/1e9),2) if eval_count and eval_ns else None,
        "input_tokens":prompt_count,
        "input_tokens_per_second":round(prompt_count/(prompt_ns/1e9),2) if prompt_count and prompt_ns else None,
        "eval_duration_ns":eval_ns,"prompt_eval_duration_ns":prompt_ns,
        "source":"Ollama /api/chat response"})
    return answer


def ollama_dashboard_status(port: int = OLLAMA_PORT, session_token: str = "") -> dict[str, Any]:
    import requests
    try:
        tags=requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags",timeout=8);tags.raise_for_status()
        ps=requests.get(f"http://{OLLAMA_HOST}:{port}/api/ps",timeout=8);ps.raise_for_status()
        models=[x.get("name") for x in tags.json().get("models",[])]
        running=ps.json().get("models",[])
        hardware=hardware_summary()
        return {"server":True,"models":models,"running_models":running,"gpus":hardware.get("gpus",[]),
                "metrics":dict(_OLLAMA_LAST_GENERATION),"gpu_count":hardware.get("gpu_count",0),
                "updated_at":time.time()}
    except Exception as exc:
        return {"server":False,"models":[],"running_models":[],"gpus":hardware_summary().get("gpus",[]),
                "metrics":dict(_OLLAMA_LAST_GENERATION),"error":str(exc)[:200],"updated_at":time.time()}


def stop_ollama_server() -> None:
    global _OLLAMA_PROCESS
    stop_vllm_server()
    if _OLLAMA_PROCESS is not None and _OLLAMA_PROCESS.poll() is None:
        _OLLAMA_PROCESS.terminate()
        try:_OLLAMA_PROCESS.wait(timeout=15)
        except subprocess.TimeoutExpired:_OLLAMA_PROCESS.kill();_OLLAMA_PROCESS.wait(timeout=5)
        log("Ollama server stopped.")


def ollama_opencode_config_snippet(public_url: str, model_id: str = OLLAMA_MODEL_ALIAS) -> str:
    provider={"name":"Kaggle Ollama","package":"@opencode/ai/providers/openai-compatible",
        "settings":{"baseURL":public_url.rstrip("/")+"/v1","apiKey":"{env:OLLAMA_API_KEY}"},
        "models":{model_id:{"name":"Qwen3.6 35B A3B Coding (Ollama, 64K)",
        "modelID":model_id,"capabilities":{"tools":True,"input":["text"],"output":["text"]},
        "limit":{"context":OLLAMA_CONTEXT,"output":4096}}}}
    return json.dumps({"$schema":"https://opencode.ai/config.json",
        "model":"ollama-kaggle/"+model_id,"providers":{"ollama-kaggle":provider}},indent=2)


def read_ollama_metrics(port: int = OLLAMA_PORT) -> dict[str, Any]:
    """Expose only real Ollama request counters and /api/ps state."""
    import requests
    response=requests.get(f"http://{OLLAMA_HOST}:{port}/api/ps",timeout=10);response.raise_for_status()
    return {"available":bool(_OLLAMA_LAST_GENERATION),"metrics":dict(_OLLAMA_LAST_GENERATION),
            "running_models":response.json().get("models",[]),"source":"Ollama /api/chat and /api/ps"}



def start_ollama_quick_tunnel(existing_url: str | None = None,
                              log_path: Path | None = None,
                              gateway_port: int = 8000,
                              timeout_seconds: int = 180) -> str:
    """Expose only the authenticated gateway over Cloudflare HTTP/2/IPv4."""
    global _CLOUDFLARED_PROCESS
    import requests
    base=f"http://127.0.0.1:{gateway_port}"
    if not requests.get(base+"/health",timeout=8).ok:
        raise RuntimeError("Authenticated Ollama gateway health failed; tunnel not started.")
    if existing_url:
        r=requests.get(existing_url.rstrip("/")+"/health",timeout=12)
        if r.ok:return existing_url.rstrip("/")
        raise RuntimeError("Supplied Cloudflare URL is not reachable.")
    install_cloudflared_if_missing()
    log_path=log_path or (WORKING/"cloudflared-ollama.log")
    command=[str(CLOUDFLARED_BIN),"tunnel","--no-autoupdate","--protocol","http2",
             "--edge-ip-version","4","--url",base]
    with log_path.open("w",encoding="utf-8") as output:
        process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,start_new_session=True,text=True)
    _CLOUDFLARED_PROCESS=process
    deadline=time.monotonic()+timeout_seconds
    while time.monotonic()<deadline:
        time.sleep(2)
        if process.poll() is not None:
            raise RuntimeError("cloudflared exited: "+log_path.read_text(encoding="utf-8",errors="replace")[-3000:])
        url=_extract_tunnel_url(log_path.read_text(encoding="utf-8",errors="replace"))
        if url:
            try:
                if requests.get(url+"/health",timeout=10).ok:
                    log("Authenticated Ollama gateway verified through Cloudflare HTTP/2/IPv4.")
                    return url
            except Exception:pass
    process.terminate()
    raise TimeoutError("Cloudflare did not pass the Ollama gateway health check. See "+str(log_path))


def verify_ollama_public_endpoint(public_url: str, expected_model: str = OLLAMA_MODEL_ALIAS) -> dict[str, Any]:
    import requests
    base=public_url.rstrip("/")
    unauth=requests.get(base+"/v1/models",timeout=20)
    if unauth.status_code not in (401,403):
        raise RuntimeError("Public gateway did not reject unauthenticated /v1/models.")
    headers={"Authorization":"Bearer "+_read_key(),"Content-Type":"application/json"}
    models=requests.get(base+"/v1/models",headers=headers,timeout=30);models.raise_for_status()
    ids=[x.get("id") for x in models.json().get("data",[]) if isinstance(x,dict)]
    matched=next((item for item in ids if item==expected_model or item==expected_model+":latest"),None)
    if not matched:raise RuntimeError("Expected Ollama model is not advertised: "+str(ids))
    chat=requests.post(base+"/v1/chat/completions",headers=headers,
        json={"model":matched,"messages":[{"role":"user","content":"Reply exactly: Ollama inference verified."}],
              "max_tokens":24,"stream":False},timeout=600)
    chat.raise_for_status()
    choices=chat.json().get("choices",[])
    answer=choices[0].get("message",{}).get("content","") if choices else ""
    if not answer:raise RuntimeError("OpenAI-compatible Ollama inference returned an empty response.")
    print("Authenticated Ollama inference response:",str(answer)[:400])
    return {"model_id":expected_model,"url":base,"unauthenticated_status":unauth.status_code,
            "authenticated_status":chat.status_code,"generated_response":str(answer)[:400]}


def verify_ollama_model_context(model: str = OLLAMA_MODEL_ALIAS,
                                context: int = OLLAMA_CONTEXT) -> dict[str, Any]:
    import requests
    response=requests.post(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/show",
                           json={"name":model},timeout=60)
    response.raise_for_status();data=response.json()
    params=str(data.get("parameters","")).replace("="," ")
    if f"num_ctx {context}" not in params:
        raise RuntimeError("Ollama model does not report the required num_ctx "+str(context))
    model_info=data.get("model_info",{})
    native=[int(v) for k,v in model_info.items() if str(k).endswith("context_length") and isinstance(v,(int,float))]
    if native and max(native)<context:
        raise RuntimeError("Model's declared native context is below the requested context.")
    return {"model":model,"requested_context":context,"num_ctx_verified":True,
            "native_context":max(native) if native else "not exposed by model metadata"}


# Ollama key compatibility: the same private random key is used by the gateway and OpenCode.
API_KEY_FILE = Path("/tmp/ollama_api_key")
def ensure_api_key(value: str | None = None) -> str:
    key=(value or os.environ.get("OLLAMA_API_KEY") or os.environ.get("VLLM_API_KEY") or "").strip() or secrets.token_urlsafe(32)
    API_KEY_FILE.write_text(key+"\n",encoding="utf-8");API_KEY_FILE.chmod(0o600)
    os.environ["OLLAMA_API_KEY"]=key
    return key

def _read_key() -> str:
    key=os.environ.get("OLLAMA_API_KEY","").strip()
    if not key and API_KEY_FILE.is_file():key=API_KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:raise RuntimeError("Ollama gateway API key is unavailable; run ensure_api_key().")
    return key


def upload_runtime_cache(username: str, slug: str, env: dict[str,str], force: bool = False) -> bool:
    """Store portable runtime metadata; Ollama CLI is installed per Kaggle session."""
    try:
        import torch
        torch_version,cuda_version=torch.__version__,torch.version.cuda
    except Exception:torch_version,cuda_version=None,None
    try:ollama_version=subprocess.run(["ollama","--version"],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=20,check=False).stdout.strip()
    except Exception:ollama_version=None
    cloudflared_cmd=shutil.which("cloudflared")
    cloudflared_version=None
    if cloudflared_cmd:
        v=subprocess.run([cloudflared_cmd,"--version"],text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=30,check=False)
        cloudflared_version=(v.stdout or "").strip()
    meta={"format":RUNTIME_CACHE_FORMAT,"python":platform.python_version(),"machine":platform.machine(),
          "torch":torch_version,"cuda":cuda_version,"ollama":ollama_version,
          "gpu_names":_gpu_names(),"cloudflared_version":cloudflared_version}
    stage=WORKING/"ollama-runtime-dataset-stage";_clean_stage(stage)
    (stage/"runtime-manifest.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    if cloudflared_cmd:
        shutil.copy2(Path(cloudflared_cmd).resolve(),stage/"cloudflared");(stage/"cloudflared").chmod(0o755)
    _write_dataset_metadata(stage,username,slug,"Private Ollama Environment Cache",
        "Portable runtime metadata and optional cloudflared binary; Ollama is installed for each Kaggle session.")
    attached=find_attached_dataset(username,slug,"runtime-manifest.json")
    if attached and not force:
        try:
            if json.loads((attached/"runtime-manifest.json").read_text(encoding="utf-8"))==meta:
                log("Ollama environment cache matches; skipping duplicate upload.");return False
        except Exception:pass
    _upload_create_or_version(stage,username,slug,env,"Update Ollama environment cache")
    return True
