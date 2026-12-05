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
from pathlib import Path, PurePosixPath
from typing import Any, Callable

WORKING = Path("/kaggle/working")
OLLAMA_LOG = WORKING / "ollama-server.log"
_PUBLIC_PROXY_SERVER = None
_PUBLIC_PROXY_PORT = None
_CLOUDFLARED_PROCESS = None
_OLLAMA_TOTAL_OUTPUT_TOKENS = 0
INPUT_ROOT = Path("/kaggle/input/datasets")
API_KEY_FILE = Path("/tmp/ollama_api_key")
MODEL_CACHE_FORMAT = "ollama.model-store.v1"
RUNTIME_CACHE_FORMAT = "ollama.environment-cache.v1"
CLOUDFLARED_BIN = Path("/root/.local/bin/cloudflared")
def log(message: str) -> None:
    print("[Ollama Kaggle] " + redact(str(message)), flush=True)

def redact(text: str) -> str:
    text = re.sub(r"(?i)(authorization\s*:\s*bearer\s+)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(KAGGLE_API_TOKEN\s*=\s*)\S+", r"\1<redacted>", text)
    text = re.sub(r"(?i)(OLLAMA_API_KEY)(\s*=\s*)\S+", r"\1\2<redacted>", text)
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
    home = Path("/tmp/ollama-kaggle-home")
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
                    print(f"[Ollama Kaggle] {heartbeat_label} still running ({int(now - (deadline - timeout)) if deadline and timeout else int(now - last_heartbeat)}s elapsed)."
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

def configure_ollama_gpu_visibility(gpu_ids: str = "") -> dict[str, Any]:
    """Apply the Strata-style GPU_IDS selector before the Ollama daemon starts.

    Empty GPU_IDS preserves Kaggle's full visible GPU set. A comma-separated
    list selects physical nvidia-smi indices and is translated to
    CUDA_VISIBLE_DEVICES for the Ollama process.
    """
    raw = str(gpu_ids or "").strip()
    inventory = _gpu_inventory()
    if not inventory:
        raise RuntimeError("No NVIDIA GPUs are visible to configure for Ollama.")
    if not raw:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        selected = inventory
        selection = "all visible GPUs (automatic)"
    else:
        try:
            indices = [int(item.strip()) for item in raw.split(",")]
        except ValueError as exc:
            raise ValueError("GPU_IDS must be blank or a comma-separated list such as '0,1'.") from exc
        if not indices or len(indices) != len(set(indices)) or any(index < 0 for index in indices):
            raise ValueError("GPU_IDS must contain unique, non-negative GPU indices.")
        by_index = {int(item["index"]): item for item in inventory}
        missing = [index for index in indices if index not in by_index]
        if missing:
            raise ValueError(f"GPU_IDS references unavailable GPU indices: {missing}. Available: {sorted(by_index)}")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, indices))
        selected = [by_index[index] for index in indices]
        selection = ",".join(map(str, indices))
    log("Ollama GPU visibility configured: " + selection)
    return {"gpu_ids": raw, "selection": selection,
            "visible_gpu_count": len(selected),
            "gpu_names": [item["name"] for item in selected],
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "all")}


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
        log("No Ollama environment cache attached; Ollama will be installed for this runtime.")
        return False
    try:
        meta = json.loads((ds / "runtime-manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Cannot read Ollama environment-cache manifest.") from exc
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
    log("Environment metadata restored; Ollama will be installed/validated for this runtime.")
    return True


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





def _extract_tunnel_url(text: str) -> str | None:
    match = re.search(r"https://[A-Za-z0-9-]+\.trycloudflare\.com", text)
    return match.group(0) if match else None






_DASHBOARD_SESSIONS: dict[str, float] = {}
_DASHBOARD_SESSION_TTL = 12 * 60 * 60
_DASHBOARD_TPS_SNAPSHOTS: dict[str, tuple[float, float]] = {}
_DASHBOARD_TPS_LOCK = threading.Lock()



_DASHBOARD_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen Ollama Dashboard</title>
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
<h2>Dashboard sign in</h2><p class="muted">Enter the Ollama API key printed by the final Kaggle notebook cell. The key is verified server-side and is not saved in this browser.</p>
<form id="loginform"><input id="apikey" type="password" autocomplete="off" placeholder="Paste Kaggle Ollama API key" required><p id="loginerror" class="error"></p><button id="loginbtn" type="submit">Unlock dashboard</button></form>
</section>
<section id="app" class="hidden">
<div class="grid">
<div class="metric"><small>SERVER</small><strong id="server">—</strong><small>Ollama health</small></div>
<div class="metric"><small>MODEL</small><strong id="model" style="font-size:15px;overflow-wrap:anywhere">—</strong><small>Loaded model ID</small></div>
<div class="metric"><small>GPU COUNT</small><strong id="gpucount">—</strong><small>Visible NVIDIA GPUs</small></div>
<div class="metric"><small>OUTPUT TOKENS</small><strong id="tokens">—</strong><small>Generated tokens total</small></div>
<div class="metric"><small>CONTEXT WINDOW</small><strong id="context">65,536</strong><small>Configured tokens</small></div>
 <div class="metric"><small>LATEST OUTPUT SPEED</small><strong id="tps">Unavailable</strong><small>Measured from latest Ollama chat response</small></div>
<div class="metric"><small>LOADED MODELS</small><strong id="running">—</strong><small>Ollama /api/ps</small></div>
<div class="metric"><small>REQUEST QUEUE</small><strong id="waiting">Unavailable</strong><small>Not exposed by Ollama API</small></div>
</div>
<section class="panel"><div class="top"><h2>GPU monitoring</h2><span class="muted" id="updated">Waiting for metrics…</span></div><div id="gpus"></div></section>
<section class="panel"><div class="top"><h2>Model chat</h2><span class="pill">Authenticated</span></div>
<div id="chatlog"><div class="msg assistant">Dashboard connected. Send a message to your Kaggle-hosted model.</div></div>
<form id="chatform" class="chatrow"><textarea id="prompt" placeholder="Message your Qwen model…" required></textarea><button id="send" type="submit">Send</button></form>
<p id="requestmetrics" class="muted">Request timing and token metrics appear after a completed response.</p><p class="muted">Chat streams through the authenticated gateway. Your API key is never placed in model requests from this page.</p>
</section>
</section></main>
<script>
let sessionToken=null;let chatHistory=[];
const $=id=>document.getElementById(id);
function message(role,text){const el=document.createElement('div');el.className='msg '+role;el.textContent=text;$('chatlog').appendChild(el);$('chatlog').scrollTop=$('chatlog').scrollHeight;return el}
async function api(path,body){const r=await fetch(path,{method:body?'POST':'GET',headers:{'Content-Type':'application/json','Authorization':'Bearer '+sessionToken},body:body?JSON.stringify(body):undefined,cache:'no-store'});const d=await r.json().catch(()=>({error:'Invalid server response'}));if(!r.ok)throw new Error(d.error||('HTTP '+r.status));return d}
$('loginform').addEventListener('submit',async e=>{e.preventDefault();$('loginbtn').disabled=true;$('loginerror').textContent='Checking key…';try{const r=await fetch('/dashboard/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:$('apikey').value})});const d=await r.json();if(!r.ok)throw new Error(d.error||'Invalid API key');sessionToken=d.token;$('apikey').value='';$('login').classList.add('hidden');$('app').classList.remove('hidden');$('connection').textContent='CONNECTED';$('connection').className='pill';await refresh();setInterval(refresh,5000)}catch(err){$('loginerror').textContent=err.message}finally{$('loginbtn').disabled=false}});
async function refresh(){try{const d=await api('/dashboard/status');$('server').textContent=d.server?'ONLINE':'OFFLINE';$('server').className=d.server?'ok':'error';$('model').textContent=(d.models||[]).join(', ')||'Not detected';$('gpucount').textContent=(d.gpus||[]).length;$('tokens').textContent=d.metrics?.output_tokens_total??'—';$('context').textContent=Number(d.context_window||65536).toLocaleString();const tps=d.metrics?.output_tokens_per_second;$('tps').textContent=Number.isFinite(tps)?tps.toFixed(1)+' tok/s':'Unavailable';$('running').textContent=d.running_models?.length??'—';$('waiting').textContent='Unavailable';const m=d.metrics||{};const ttf=Number.isFinite(m.time_to_first_token_seconds)?m.time_to_first_token_seconds.toFixed(2)+'s':'Unavailable';const inp=Number.isFinite(m.input_tokens_per_second)?m.input_tokens_per_second.toFixed(1)+' tok/s':'Unavailable';const pd=Number.isFinite(m.prompt_eval_duration_ns)?(m.prompt_eval_duration_ns/1e9).toFixed(2)+'s':'Unavailable';const gd=Number.isFinite(m.eval_duration_ns)?(m.eval_duration_ns/1e9).toFixed(2)+'s':'Unavailable';$('requestmetrics').textContent='Last request: '+(m.request_status||'Unavailable')+' · TTFT '+ttf+' · Input '+inp+' · Prompt '+pd+' · Generation '+gd;$('updated').textContent='Updated '+new Date().toLocaleTimeString();$('gpus').replaceChildren();(d.gpus||[]).forEach(g=>{const box=document.createElement('div');box.className='gpu';const total=g.memory_total_mib||0,used=g.memory_used_mib||0,pct=total?Math.min(100,used/total*100):0;box.innerHTML='';const name=document.createElement('strong');name.textContent='GPU '+g.index+' · '+g.name;const info=document.createElement('div');info.className='muted';info.textContent=used+' / '+total+' MiB VRAM · '+g.utilization_percent+'% utilization · '+(g.temperature_c??'—')+'°C';const bar=document.createElement('div');bar.className='bar';const fill=document.createElement('i');fill.style.width=pct+'%';bar.appendChild(fill);box.append(name,info,bar);$('gpus').appendChild(box)})}catch(err){$('updated').textContent='Monitoring error: '+err.message}}
$('chatform').addEventListener('submit',async e=>{e.preventDefault();const prompt=$('prompt').value.trim();if(!prompt)return;$('prompt').value='';message('user',prompt);const pending=message('assistant','Generating…');$('send').disabled=true;let answer='';try{const r=await fetch('/dashboard/chat',{method:'POST',headers:{'Content-Type':'application/json','Authorization':'Bearer '+sessionToken},body:JSON.stringify({message:prompt,history:chatHistory}),cache:'no-store'});if(!r.ok){const d=await r.json().catch(()=>({error:'Chat request failed'}));throw new Error(d.error||('HTTP '+r.status))}const reader=r.body.getReader();const decoder=new TextDecoder();let buffer='';while(true){const part=await reader.read();if(part.done)break;buffer+=decoder.decode(part.value,{stream:true});const events=buffer.split('\n\n');buffer=events.pop();for(const event of events){const line=event.split('\n').find(x=>x.startsWith('data: '));if(!line)continue;const d=JSON.parse(line.slice(6));if(d.token){answer+=d.token;pending.textContent=answer;$('chatlog').scrollTop=$('chatlog').scrollHeight}if(d.error)throw new Error(d.error);if(d.done){answer=d.response||answer;pending.textContent=answer}}}if(!answer)throw new Error('Model returned an empty response');chatHistory.push({role:'user',content:prompt},{role:'assistant',content:answer});if(chatHistory.length>40)chatHistory=chatHistory.slice(-40);await refresh()}catch(err){pending.textContent='Error: '+err.message;pending.className='msg assistant error'}finally{$('send').disabled=false}});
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




OLLAMA_PORT = 11434
OLLAMA_HOST = "127.0.0.1"
OLLAMA_MODELS_DIR = Path("/root/strata-local")
OLLAMA_LOG = WORKING / "ollama-server.log"
OLLAMA_SOURCE_MODEL = "qwen3.6:35b-a3b-coding"
OLLAMA_MODEL_ALIAS = "qwen3.6-35b-coding-64k"
OLLAMA_CONTEXT_LENGTH = 65536
OLLAMA_CONTEXT = OLLAMA_CONTEXT_LENGTH
OLLAMA_QUANTIZATION = "Q4_K_M"
OLLAMA_MODEL_SIZE_GB = 23.5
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
    """Start a single loopback-only Ollama daemon with the selected model store."""
    global _OLLAMA_PROCESS
    models_dir = Path(models_dir or OLLAMA_MODELS_DIR).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    if not 1 <= int(port) <= 65535:
        raise ValueError("OLLAMA_PORT must be between 1 and 65535.")
    env = os.environ.copy()
    env.update({"OLLAMA_HOST": f"{OLLAMA_HOST}:{port}", "OLLAMA_MODELS": str(models_dir),
                "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
                "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"})
    import requests
    try:
        response = requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags", timeout=2)
    except requests.RequestException:
        response = None
    if response is not None:
        if not response.ok:
            raise RuntimeError("An Ollama service already responds on the requested port but is unhealthy; refusing to start a duplicate daemon.")
        if not ollama_server_matches_configuration(models_dir, port):
            raise RuntimeError("An Ollama daemon already responds, but its model-store directory or loopback binding cannot be verified.")
        log("Reusing the already-running Ollama daemon with matching model-store configuration.")
        os.environ.update({k: v for k, v in env.items() if k.startswith("OLLAMA_")})
        return "reused existing Ollama server"
    process_list = subprocess.run(["ps", "-eo", "pid,args"], text=True, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, timeout=5, check=False)
    if any(line.strip().endswith("ollama serve") for line in (process_list.stdout or "").splitlines()[1:]):
        raise RuntimeError("An Ollama server process already exists but its API is not healthy; refusing to start a duplicate.")
    OLLAMA_LOG.parent.mkdir(parents=True, exist_ok=True)
    with OLLAMA_LOG.open("w", encoding="utf-8") as output:
        _OLLAMA_PROCESS = subprocess.Popen(
            [shutil.which("ollama") or "ollama", "serve"], stdout=output,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
            start_new_session=True, text=True)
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
    if model != OLLAMA_SOURCE_MODEL:
        raise ValueError("This launcher only pulls the pinned exact source model tag: " + OLLAMA_SOURCE_MODEL)
    models_dir = Path(models_dir or OLLAMA_MODELS_DIR)
    env = os.environ.copy()
    env.update({"OLLAMA_HOST": f"{OLLAMA_HOST}:{OLLAMA_PORT}", "OLLAMA_MODELS": str(models_dir)})
    run_streaming(["ollama", "pull", model], timeout=7200, env=env,
                  heartbeat_interval=30, heartbeat_label="Ollama model pull",
                  progress_paths=[models_dir])
    verified = verify_ollama_model(model, expected_quantization=OLLAMA_QUANTIZATION)
    return {**verified, "model_store": str(models_dir)}





def ollama_server_matches_configuration(models_dir: Path | None = None, port: int = OLLAMA_PORT) -> bool:
    """Return true only when a responding daemon uses this model store and a loopback bind."""
    import requests
    models_dir = Path(models_dir or OLLAMA_MODELS_DIR).resolve()
    response = requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags", timeout=4)
    if not response.ok:
        return False
    ps = subprocess.run(["ps", "-eo", "pid,args"], text=True, stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL, timeout=5, check=False)
    daemon_pid = None
    for line in (ps.stdout or "").splitlines()[1:]:
        fields = line.strip().split(None, 1)
        if len(fields) == 2 and fields[1].strip().endswith("ollama serve"):
            daemon_pid = int(fields[0])
            break
    if daemon_pid is None:
        return False
    try:
        rows = Path(f"/proc/{daemon_pid}/environ").read_bytes().split(b"\0")
        daemon_models = next((x.split(b"=", 1)[1].decode() for x in rows if x.startswith(b"OLLAMA_MODELS=")), None)
        daemon_host = next((x.split(b"=", 1)[1].decode() for x in rows if x.startswith(b"OLLAMA_HOST=")), None)
    except Exception:
        return False
    return bool(daemon_models and Path(daemon_models).resolve() == models_dir
                and daemon_host and daemon_host.startswith(("127.0.0.1:", "localhost:")))



def verify_ollama_model(model: str = OLLAMA_SOURCE_MODEL,
                        expected_quantization: str = OLLAMA_QUANTIZATION) -> dict[str, Any]:
    """Verify the exact GGUF tag, architecture, tokenizer/template metadata and quantization."""
    import requests
    if model not in {OLLAMA_SOURCE_MODEL, OLLAMA_MODEL_ALIAS}:
        raise ValueError("Model verification is restricted to the pinned source tag and its 64K alias.")
    tags = requests.get(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/tags", timeout=15)
    tags.raise_for_status()
    rows = tags.json().get("models", [])
    found = next((x for x in rows if x.get("name") in {model, model + ":latest"}), None)
    if not found:
        raise RuntimeError("Exact requested Ollama model is not installed: " + model)
    show = requests.post(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/show",
                         json={"name": model}, timeout=60)
    show.raise_for_status()
    data = show.json()
    details = data.get("details", {})
    family = str(details.get("family", "")).lower()
    quant = str(details.get("quantization_level", "")).upper()
    model_info = data.get("model_info", {})
    architecture = str(model_info.get("general.architecture", "")).lower()
    tokenizer_keys = [key for key in model_info if str(key).startswith("tokenizer.")]
    if str(details.get("format", "")).lower() != "gguf":
        raise RuntimeError("Expected an Ollama GGUF checkpoint; reported format: " + str(details.get("format")))
    if family not in {"qwen35moe", "qwen3_5", "qwen3.5"}:
        raise RuntimeError("Unexpected model family: " + (family or "not reported"))
    if architecture not in {"qwen35moe", "qwen3_5", "qwen3.5"}:
        raise RuntimeError("Unexpected or missing GGUF architecture metadata: " + (architecture or "not reported"))
    if not tokenizer_keys or not str(data.get("template", "")).strip():
        raise RuntimeError("GGUF tokenizer metadata or Ollama chat template is missing; refusing an incomplete checkpoint.")
    if expected_quantization and quant != expected_quantization.upper():
        raise RuntimeError("Expected " + expected_quantization + " quantization; got " + (quant or "unknown"))
    size_bytes = int(found.get("size") or 0)
    if size_bytes and not (21 * 1024**3 <= size_bytes <= 26 * 1024**3):
        raise RuntimeError("Checkpoint size is outside the expected 21–26 GiB range: " + str(size_bytes))
    return {"name": found.get("name"), "digest": found.get("digest"),
            "size_bytes": size_bytes or None, "family": family,
            "architecture": architecture, "tokenizer_metadata_keys": len(tokenizer_keys),
            "quantization": quant, "format": "gguf", "template_verified": True}


def create_ollama_model(source_model: str = OLLAMA_SOURCE_MODEL,
                        alias: str = OLLAMA_MODEL_ALIAS,
                        context: int = OLLAMA_CONTEXT) -> dict[str, Any]:
    if source_model != OLLAMA_SOURCE_MODEL or alias != OLLAMA_MODEL_ALIAS:
        raise ValueError("Launcher is pinned to the exact Qwen3.6 coding model and served alias.")
    if context != OLLAMA_CONTEXT:
        raise ValueError("Launcher is pinned to 65,536 tokens.")
    source = verify_ollama_model(source_model, expected_quantization=OLLAMA_QUANTIZATION)
    modelfile = WORKING / "Modelfile.qwen35b-64k"
    modelfile.write_text(
        f"FROM {source_model}\nPARAMETER num_ctx {context}\nPARAMETER num_predict 4096\n",
        encoding="utf-8")
    run_command(["ollama", "create", alias, "-f", str(modelfile)], timeout=1800)
    context_info = verify_ollama_model_context(alias, context)
    return {"source": source, "model": alias, **context_info}


def create_ollama_64k_model(source_model: str = OLLAMA_SOURCE_MODEL,
                            alias: str = OLLAMA_MODEL_ALIAS,
                            context: int = OLLAMA_CONTEXT) -> dict[str, Any]:
    return create_ollama_model(source_model, alias, context)


def ollama_gpu_preflight(model_size_gb: float = OLLAMA_MODEL_SIZE_GB) -> dict[str, Any]:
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
    required_total_mib = int(model_size_gb * 1024 + 4096)
    if sum(free) < required_total_mib or min(free) < 8192:
        raise RuntimeError("Insufficient free VRAM for the selected model plus estimated KV/runtime headroom; free MiB per GPU: " + str(free))
    if not hardware_summary().get("torch", {}).get("cuda_available"):
        raise RuntimeError("CUDA is not available in the selected Kaggle GPU runtime.")
    log("Ollama uses automatic layer placement across visible GPUs; actual runner allocation will be verified after generation.")
    return {"engine": "Ollama", "visible_gpu_count": len(inventory),
            "gpu_names": [x["name"] for x in inventory], "first_two_free_mib": free,
            "model_size_estimate_gb": model_size_gb, "placement": "automatic; runtime verification required"}


def verify_ollama_gpu_allocation(minimum_memory_mib: int = 1024) -> dict[str, Any]:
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


def restore_ollama_model_cache(owner: str, slug: str, model_store: Path,
                               restore_mode: str = "copy", workers: int = 8) -> bool:
    """Restore the native Ollama store using the Qwen launcher copy/symlink workflow.

    copy: materialize verified files into local model storage with concurrent byte progress.
    symlink: link verified files from the attached Kaggle Dataset without a second copy.
    """
    if restore_mode not in {"copy", "symlink"}:
        raise ValueError("restore_mode must be 'copy' or 'symlink'.")
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    ds = find_attached_dataset(owner, slug, "ollama-cache-manifest.json")
    if not ds:
        log("No Ollama model-store dataset attached; Ollama will pull the exact model tag.")
        return False
    try:
        manifest = json.loads((ds / "ollama-cache-manifest.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Cannot read Ollama model-store manifest.") from exc
    if manifest.get("format") != MODEL_CACHE_FORMAT:
        log("Attached model cache is not an Ollama model store; refusing to treat it as one.")
        return False
    if manifest.get("model") != OLLAMA_SOURCE_MODEL:
        raise RuntimeError("Attached Ollama cache belongs to a different source model tag.")
    entries = manifest.get("files", [])
    if not entries:
        raise RuntimeError("Ollama model-store manifest is empty.")

    # Validate every source path, size and digest before writing anything locally.
    validated: list[tuple[Path, Path, int, str]] = []
    for item in entries:
        rel = PurePosixPath(item["relative_path"])
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise RuntimeError("Unsafe Ollama cache path: " + str(rel))
        src = ds / item["dataset_name"]
        dst = model_store.joinpath(*rel.parts)
        size, digest = int(item["size"]), str(item["sha256"])
        if not src.is_file() or src.stat().st_size != size or _sha256(src) != digest:
            raise RuntimeError("Ollama model-store integrity validation failed (size/SHA-256): " + item["dataset_name"])
        validated.append((src, dst, size, digest))

    total_bytes = sum(size for _src, _dst, size, _digest in validated)
    model_store.mkdir(parents=True, exist_ok=True)
    log(f"Restoring {len(validated)} native Ollama files ({total_bytes / (1024**3):.2f} GiB) using {restore_mode} mode.")

    if restore_mode == "symlink":
        created = already_linked = already_present = 0
        for src, dst, size, digest in validated:
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_symlink():
                try:
                    if dst.resolve(strict=True) == src.resolve(strict=True) and dst.stat().st_size == size:
                        already_linked += 1
                        continue
                except OSError:
                    pass
                dst.unlink()
            elif dst.is_file():
                if dst.stat().st_size == size and _sha256(dst) == digest:
                    already_present += 1
                    continue
                dst.unlink()
            elif dst.exists():
                raise RuntimeError("Restore target is not a regular file: " + str(dst))
            dst.symlink_to(src.resolve())
            created += 1
        if not (model_store / "manifests").is_dir() or not (model_store / "blobs").is_dir():
            raise RuntimeError("Restored Ollama cache is incomplete: manifests/ or blobs/ is missing.")
        log(f"Ollama cache linked: {created} links created, {already_linked} already linked, {already_present} verified local files reused.")
        log("Symlink mode avoids the extra local copy; Kaggle still stages the attached Dataset into the session.")
        return True

    # Keep valid local files and estimate only the additional bytes that must be copied.
    existing_bytes = 0
    for _src, dst, size, digest in validated:
        if not dst.is_symlink() and dst.is_file() and dst.stat().st_size == size and _sha256(dst) == digest:
            existing_bytes += size
    bytes_to_copy = total_bytes - existing_bytes
    free_bytes = shutil.disk_usage(model_store).free
    if bytes_to_copy > free_bytes:
        raise RuntimeError(
            f"Insufficient free disk space for Ollama cache restore: need {bytes_to_copy / (1024**3):.2f} GiB, "
            f"available {free_bytes / (1024**3):.2f} GiB. Use MODEL_RESTORE_MODE='symlink' or free disk space."
        )

    state: dict[str, Any] = {
        "progress_bytes": existing_bytes, "copied_bytes": 0, "completed": set(),
        "active": set(), "last_report_time": 0.0, "last_report_bytes": 0, "printed": False,
    }
    lock = threading.Lock()
    started = time.monotonic()
    file_count = len(validated)

    def progress_callback(delta: int, dst: Path, event: str) -> None:
        now = time.monotonic()
        with lock:
            key = str(dst)
            if event == "start":
                state["active"].add(key)
            elif event == "progress":
                state["progress_bytes"] += delta
                state["copied_bytes"] += delta
            elif event == "complete":
                state["active"].discard(key)
                state["completed"].add(key)
            finished = state["progress_bytes"] >= total_bytes and len(state["completed"]) >= file_count and not state["active"]
            should_report = (
                not state["printed"] or now - state["last_report_time"] >= 1.5
                or state["progress_bytes"] - state["last_report_bytes"] >= 512 * 1024 * 1024
                or finished
            )
            if not should_report:
                return
            elapsed = max(now - started, 0.001)
            pct = 100.0 if total_bytes == 0 else min(100.0, 100 * state["progress_bytes"] / total_bytes)
            speed = state["copied_bytes"] / (1024**2) / elapsed
            elapsed_s = int(elapsed)
            elapsed_text = f"{elapsed_s // 3600:02d}:{(elapsed_s % 3600) // 60:02d}:{elapsed_s % 60:02d}"
            print(
                "\r[Ollama Kaggle] Model cache restore: "
                f"{state['progress_bytes'] / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB "
                f"({pct:.1f}%) | {len(state['completed'])}/{file_count} files complete "
                f"| {len(state['active'])} copying | {speed:.1f} MiB/s | {elapsed_text} elapsed",
                end="", flush=True,
            )
            state["last_report_time"] = now
            state["last_report_bytes"] = state["progress_bytes"]
            state["printed"] = True

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_copy_verified, src, dst, progress_callback): (src, dst, size, digest)
                for src, dst, size, digest in validated
            }
            for future in concurrent.futures.as_completed(futures):
                src, dst, size, digest = futures[future]
                future.result()
                if not dst.is_file() or dst.stat().st_size != size or _sha256(dst) != digest:
                    raise RuntimeError("Restored Ollama cache file failed post-copy SHA-256 validation: " + str(dst))
    finally:
        if state["printed"]:
            print(flush=True)

    if not (model_store / "manifests").is_dir() or not (model_store / "blobs").is_dir():
        raise RuntimeError("Restored Ollama cache is incomplete: manifests/ or blobs/ is missing.")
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
    model_root = model_store.resolve()
    input_root = INPUT_ROOT.resolve()
    files = []
    for path in sorted(model_store.rglob("*")):
        if not path.is_file():
            continue
        if path.is_symlink():
            resolved = path.resolve(strict=True)
            if not (resolved.is_relative_to(model_root) or resolved.is_relative_to(input_root)):
                raise RuntimeError("Ollama model-store symlink escapes the model store and Kaggle input mounts: " + str(path))
        files.append(path)
    if not files or not any(p.is_file() for p in (model_store / "manifests").rglob("*")) or not any(p.is_file() for p in (model_store / "blobs").rglob("*")):
        raise RuntimeError("Ollama model store is incomplete; both manifests/ and blobs/ must contain files.")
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
    attached = find_attached_dataset(username, slug, "ollama-cache-manifest.json")
    if attached and not force:
        try:
            old = json.loads((attached / "ollama-cache-manifest.json").read_text(encoding="utf-8"))
            if old == manifest:
                log("Ollama model-store manifest and SHA-256 hashes match; skipping duplicate upload.")
                return False
        except Exception:
            pass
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
                page=_DASHBOARD_HTML.replace("Ollama","Ollama").replace("OLLAMA","OLLAMA").encode()
                self.send_response(200);self.send_header("Content-Type","text/html; charset=utf-8")
                self.send_header("Content-Length",str(len(page)));self.send_header("Cache-Control","no-store");self.end_headers()
                if self.command!="HEAD": self.wfile.write(page)
                return
            if path == "/dashboard/login" and self.command == "POST":
                try: token=_dashboard_login(json.loads(body or b"{}").get("api_key"))
                except Exception: token=None
                self._json(200 if token else 401,{"token":token,"expires_in":_DASHBOARD_SESSION_TTL} if token else {"error":"Invalid API key."})
                return
            if path in {"/dashboard/status","/dashboard/chat"}:
                h=self.headers.get("Authorization",""); token=h[7:] if h.startswith("Bearer ") else ""
                if not _dashboard_session_valid(token): self._json(401,{"error":"Dashboard session expired or unauthorized."});return
                try:
                    if path=="/dashboard/status" and self.command=="GET":
                        self._json(200,ollama_dashboard_status(ollama_port,token))
                    elif path=="/dashboard/chat" and self.command=="POST":
                        p=json.loads(body or b"{}")
                        self.send_response(200)
                        self.send_header("Content-Type","text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control","no-cache, no-transform")
                        self.send_header("Connection","close")
                        self.send_header("X-Accel-Buffering","no")
                        self.end_headers()
                        def emit(event: dict[str, Any]) -> None:
                            try:
                                self.wfile.write(("data: "+json.dumps(event,ensure_ascii=False)+"\n\n").encode("utf-8"))
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError):
                                pass
                        try:
                            answer=ollama_dashboard_chat(p.get("message",""),ollama_port,p.get("history"),
                                on_token=lambda token_piece: emit({"token":token_piece}))
                            emit({"done":True,"response":answer,"metrics":_OLLAMA_LAST_GENERATION})
                        except Exception as exc:
                            emit({"error":redact(str(exc))[:500]})
                    else:self._json(405,{"error":"Method not allowed."})
                except Exception as exc:
                    if not self.wfile.closed:
                        self._json(502,{"error":redact(str(exc))[:600]})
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
    """Verify the configured alias and start the authenticated gateway without a warm-up inference."""
    if model != OLLAMA_MODEL_ALIAS:
        raise ValueError("Only the verified 64K Qwen3.6 coding alias may be launched.")
    verify_ollama_model_context(model, OLLAMA_CONTEXT)
    return str(ollama_openai_gateway(OLLAMA_PORT,gateway_port))


def launch_ollama_stack(
    model_root: Path,
    source_model: str = OLLAMA_SOURCE_MODEL,
    model_alias: str = OLLAMA_MODEL_ALIAS,
    context: int = OLLAMA_CONTEXT,
    ollama_port: int = OLLAMA_PORT,
    gateway_port: int = 8000,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the complete Ollama equivalent of Strata's single launch stage.

    Starts/reuses the engine, waits for its native API, pulls the pinned model
    only when absent, creates and verifies the context-configured alias, then
    starts and authenticates the local OpenAI-compatible gateway before
    exposing that gateway through a verified Cloudflare Quick Tunnel.
    """
    if source_model != OLLAMA_SOURCE_MODEL or model_alias != OLLAMA_MODEL_ALIAS:
        raise ValueError("Only the pinned Qwen3.6 source model and verified 64K alias may be launched.")
    if int(context) != OLLAMA_CONTEXT:
        raise ValueError(f"This launcher requires the pinned {OLLAMA_CONTEXT}-token context.")
    model_root = Path(model_root).resolve()
    server_log = start_ollama_server(model_root, ollama_port)
    engine_health = wait_ollama_health(timeout_seconds=900, port=ollama_port)

    import requests
    tags_response = requests.get(f"http://{OLLAMA_HOST}:{ollama_port}/api/tags", timeout=20)
    tags_response.raise_for_status()
    installed = [item.get("name", "") for item in tags_response.json().get("models", [])]
    source_present = any(
        name == source_model or name.startswith(source_model + ":")
        for name in installed
    )
    pull_result = None
    if not source_present:
        pull_result = pull_ollama_model(source_model, model_root)
    else:
        log("Pinned source model already exists in the restored Ollama model store.")

    model_build = create_ollama_64k_model(source_model, model_alias, context)
    model_context = verify_ollama_model_context(model_alias, context)
    ensure_api_key(api_key)
    gateway_log = launch_ollama(model_alias, gateway_port=gateway_port)
    gateway_auth = verify_ollama_gateway(gateway_port, expected_model=model_alias)
    tunnel_url = start_ollama_quick_tunnel(gateway_port=gateway_port)

    return {
        "server_log": server_log,
        "engine_health": engine_health,
        "source_model_present_before_launch": source_present,
        "model_pull": pull_result,
        "model_build": model_build,
        "model_context": model_context,
        "gateway_log": gateway_log,
        "gateway_auth": gateway_auth,
        "tunnel_url": tunnel_url,
        "model_id": model_alias,
    }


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
                          history: list[dict[str,str]] | None = None,
                          on_token: Callable[[str], None] | None = None) -> str:
    import requests
    global _OLLAMA_TOTAL_OUTPUT_TOKENS
    if not isinstance(message, str) or not message.strip():
        raise ValueError("Message cannot be empty.")
    if len(message) > 20000:
        raise ValueError("Message is too long (maximum 20,000 characters).")
    messages = []
    for item in (history or [])[-38:]:
        if isinstance(item, dict) and item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
            messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": message})
    payload = {"model": OLLAMA_MODEL_ALIAS, "messages": messages, "stream": True,
               "options": {"num_ctx": OLLAMA_CONTEXT, "num_predict": 2048}}
    started = time.monotonic()
    _OLLAMA_LAST_GENERATION.clear()
    _OLLAMA_LAST_GENERATION.update({"request_status": "running", "started_at": time.time()})
    response = None
    pieces, final = [], {}
    first_token_at = None
    try:
        response = requests.post(f"http://{OLLAMA_HOST}:{port}/api/chat", json=payload,
                                 stream=True, timeout=(15, 600))
        response.raise_for_status()
        for raw in response.iter_lines(decode_unicode=True):
            if not raw:
                continue
            row = json.loads(raw)
            piece = row.get("message", {}).get("content", "")
            if piece:
                if first_token_at is None:
                    first_token_at = time.monotonic()
                pieces.append(piece)
                if on_token is not None:
                    on_token(piece)
            if row.get("done"):
                final = row
    except Exception as exc:
        _OLLAMA_LAST_GENERATION.clear()
        _OLLAMA_LAST_GENERATION.update({"request_status": "failed", "error": redact(str(exc))[:300]})
        raise
    finally:
        if response is not None:
            response.close()
    answer = "".join(pieces)
    if not answer:
        _OLLAMA_LAST_GENERATION.clear()
        _OLLAMA_LAST_GENERATION.update({"request_status": "failed", "error": "Ollama returned an empty response."})
        raise RuntimeError("Ollama returned an empty streamed response.")
    output_count, output_ns = final.get("eval_count"), final.get("eval_duration")
    prompt_count, prompt_ns = final.get("prompt_eval_count"), final.get("prompt_eval_duration")
    _OLLAMA_TOTAL_OUTPUT_TOKENS += int(output_count or 0)
    _OLLAMA_LAST_GENERATION.clear()
    _OLLAMA_LAST_GENERATION.update({
        "output_tokens": output_count, "output_tokens_total": _OLLAMA_TOTAL_OUTPUT_TOKENS,
        "output_tokens_per_second": round(output_count / (output_ns / 1e9), 2) if output_count and output_ns else None,
        "input_tokens": prompt_count,
        "input_tokens_per_second": round(prompt_count / (prompt_ns / 1e9), 2) if prompt_count and prompt_ns else None,
        "eval_duration_ns": output_ns, "prompt_eval_duration_ns": prompt_ns,
        "total_duration_ns": final.get("total_duration"), "load_duration_ns": final.get("load_duration"),
        "time_to_first_token_seconds": round(first_token_at - started, 4) if first_token_at else None,
        "request_status": "completed", "source": "Ollama /api/chat streaming response"})
    return answer


def ollama_dashboard_status(port: int = OLLAMA_PORT, session_token: str = "") -> dict[str, Any]:
    import requests
    try:
        tags = requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags", timeout=8)
        tags.raise_for_status()
        ps = requests.get(f"http://{OLLAMA_HOST}:{port}/api/ps", timeout=8)
        ps.raise_for_status()
        models = [x.get("name") for x in tags.json().get("models", [])]
        running = ps.json().get("models", [])
        hardware = hardware_summary()
        metrics = dict(_OLLAMA_LAST_GENERATION)
        metrics.setdefault("output_tokens_total", _OLLAMA_TOTAL_OUTPUT_TOKENS)
        return {"server": True, "models": models, "running_models": running,
                "gpus": hardware.get("gpus", []), "metrics": metrics,
                "gpu_count": hardware.get("gpu_count", 0), "context_window": OLLAMA_CONTEXT,
                "updated_at": time.time()}
    except Exception as exc:
        hardware = hardware_summary()
        metrics = dict(_OLLAMA_LAST_GENERATION)
        metrics.setdefault("output_tokens_total", _OLLAMA_TOTAL_OUTPUT_TOKENS)
        return {"server": False, "models": [], "running_models": [],
                "gpus": hardware.get("gpus", []), "metrics": metrics,
                "gpu_count": hardware.get("gpu_count", 0), "context_window": OLLAMA_CONTEXT,
                "error": redact(str(exc))[:200], "updated_at": time.time()}





def stop_ollama_server() -> None:
    global _OLLAMA_PROCESS, _PUBLIC_PROXY_SERVER, _PUBLIC_PROXY_PORT, _CLOUDFLARED_PROCESS
    if _CLOUDFLARED_PROCESS is not None and _CLOUDFLARED_PROCESS.poll() is None:
        _CLOUDFLARED_PROCESS.terminate()
        try: _CLOUDFLARED_PROCESS.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _CLOUDFLARED_PROCESS.kill()
            _CLOUDFLARED_PROCESS.wait(timeout=5)
        log("Cloudflare Quick Tunnel stopped.")
    _CLOUDFLARED_PROCESS = None
    if _PUBLIC_PROXY_SERVER is not None:
        _PUBLIC_PROXY_SERVER.shutdown()
        _PUBLIC_PROXY_SERVER.server_close()
        _PUBLIC_PROXY_SERVER = None
        _PUBLIC_PROXY_PORT = None
        log("Authenticated Ollama gateway stopped.")
    if _OLLAMA_PROCESS is not None and _OLLAMA_PROCESS.poll() is None:
        _OLLAMA_PROCESS.terminate()
        try: _OLLAMA_PROCESS.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _OLLAMA_PROCESS.kill()
            _OLLAMA_PROCESS.wait(timeout=5)
        log("Ollama server stopped.")
    _OLLAMA_PROCESS = None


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
    metrics = dict(_OLLAMA_LAST_GENERATION)
    metrics.setdefault("output_tokens_total", _OLLAMA_TOTAL_OUTPUT_TOKENS)
    return {"available":bool(_OLLAMA_LAST_GENERATION),"metrics":metrics,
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
    """Verify the configured context from Ollama's parameters or returned Modelfile."""
    import re
    import requests

    response = requests.post(
        f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/show",
        json={"name": model},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()

    def extract_num_ctx(value: Any) -> int | None:
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key).strip().lower() == "num_ctx":
                    try:
                        return int(item)
                    except (TypeError, ValueError):
                        continue
            value = "\n".join(f"{key} {item}" for key, item in value.items())
        if not isinstance(value, str):
            return None
        match = re.search(r"(?im)^\s*num_ctx\s*(?:=|:)?\s*(\d+)\b", value)
        return int(match.group(1)) if match else None

    parameters = data.get("parameters", "")
    modelfile = data.get("modelfile", "")
    parameter_context = extract_num_ctx(parameters)
    modelfile_context = extract_num_ctx(modelfile)
    configured_context = parameter_context if parameter_context is not None else modelfile_context

    if configured_context != int(context):
        preview = str(parameters).strip().replace("\n", " ")[:500]
        modelfile_preview = str(modelfile).strip().replace("\n", " ")[:500]
        raise RuntimeError(
            f"Ollama model {model!r} context mismatch: expected num_ctx={context}, "
            f"found parameters={parameter_context!r}, Modelfile={modelfile_context!r}. "
            f"Parameters preview: {preview!r}; Modelfile preview: {modelfile_preview!r}"
        )

    model_info = data.get("model_info", {})
    native = [
        int(value) for key, value in model_info.items()
        if str(key).endswith("context_length") and isinstance(value, (int, float))
    ]
    if not native:
        raise RuntimeError(
            "Model native context metadata is unavailable; configured num_ctx was found "
            "but native 64K support cannot be verified."
        )
    if max(native) < int(context):
        raise RuntimeError(
            f"Model's declared native context ({max(native)}) is below requested context ({context})."
        )
    return {
        "model": model,
        "requested_context": int(context),
        "num_ctx_verified": True,
        "num_ctx_value": configured_context,
        "num_ctx_source": "parameters" if parameter_context is not None else "modelfile",
        "native_context": max(native),
    }

# Ollama key compatibility: the same private random key is used by the gateway and OpenCode.
API_KEY_FILE = Path("/tmp/ollama_api_key")
def ensure_api_key(value: str | None = None) -> str:
    key=(value or os.environ.get("OLLAMA_API_KEY") or "").strip() or secrets.token_urlsafe(32)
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
