"""Structure-preserving Kaggle helpers for the official Ollama runtime."""
from __future__ import annotations
import concurrent.futures, hashlib, json, os, platform, queue, re, shutil, signal
import subprocess, sys, threading, time, secrets, tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

WORKING = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input/datasets")
OLLAMA_ROOT = Path("/root/.ollama")
OLLAMA_MODELS_DIR = OLLAMA_ROOT / "models"
OLLAMA_BIN = Path("/usr/local/bin/ollama")
CLOUDFLARED_BIN = Path("/root/.local/bin/cloudflared")
OLLAMA_HOST = "127.0.0.1"
OLLAMA_PORT = 11434
GATEWAY_PORT = 8080
OLLAMA_SOURCE_MODEL = "qwen4:35b-a3b-q4_K_M"
# Backward-compatible alias used by older notebook cells.
OLLAMA_MODEL_ALIAS = OLLAMA_SOURCE_MODEL
OLLAMA_CONTEXT = 262144
OLLAMA_QUANTIZATION = "Q4_K_M"
MODEL_CACHE_FORMAT = "ionex.ollama-model-cache.v1"
RUNTIME_CACHE_FORMAT = "ionex.ollama-runtime-cache.v1"
API_KEY_FILE = Path("/tmp/ollama_api_key")
_OLLAMA_PROCESS = None
_GATEWAY_SERVER = None
_CLOUDFLARED_PROCESS = None
_TOTAL_OUTPUT_TOKENS = 0
_LAST_GENERATION: dict[str, Any] = {}
_SESSIONS: dict[str, float] = {}
_SESSION_TTL = 12 * 60 * 60

def log(message: str) -> None:
    print("[Ionex Ollama] " + redact(str(message)), flush=True)

def redact(text: str) -> str:
    text = re.sub(r"(?i)(authorization\\s*:\\s*bearer\\s+)\\S+", r"\\1<redacted>", text)
    text = re.sub(r"(?i)(KAGGLE_API_TOKEN\\s*=\\s*)\\S+", r"\\1<redacted>", text)
    text = re.sub(r"(?i)(OLLAMA_API_KEY\\s*=\\s*)\\S+", r"\\1<redacted>", text)
    return text

def run_command(command: list[str], *, check=True, timeout=None, env=None, capture=True):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None, env=env, timeout=timeout, check=False)
    output = redact((result.stdout or "") if capture else "")
    if output.strip(): print(output, end="" if output.endswith("\n") else "\n", flush=True)
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {redact(' '.join(command))}\\n{output[-5000:]}")
    return subprocess.CompletedProcess(command, result.returncode, output if capture else None, None)

def kaggle_env(username: str, secret_name="KAGGLE_API_TOKEN"):
    if not username or username.lower().startswith("your-"):
        raise ValueError("Set KAGGLE_USERNAME in the notebook configuration cell.")
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret(secret_name).strip()
    except Exception as exc:
        raise RuntimeError(f"Kaggle Secret {secret_name} unavailable. Add it in Add-ons > Secrets; do not paste it into code.") from exc
    if not token: raise RuntimeError("Kaggle API token secret is empty.")
    home = Path("/tmp/ionex-kaggle-home"); config = home / ".kaggle"
    config.mkdir(parents=True, exist_ok=True)
    token_path = config / "access_token"; token_path.write_text(token + "\n"); token_path.chmod(0o600)
    env = os.environ.copy()
    env.update({"HOME":str(home),"TMPDIR":"/kaggle/working/tmp","XDG_CACHE_HOME":str(home/".cache"),
                "KAGGLE_CONFIG_DIR":str(config),"KAGGLE_USERNAME":username})
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True); Path(env["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)
    for key in ("KAGGLE_CONFIG_DIR","KAGGLE_USERNAME","TMPDIR","XDG_CACHE_HOME"): os.environ[key]=env[key]
    log("Kaggle Secret loaded into a temporary private credential directory.")
    return env

def install_kaggle_cli(env=None):
    run_command([sys.executable,"-m","pip","install","--quiet","--upgrade","kaggle"],timeout=900,env=env)
    run_command(["kaggle","--version"],timeout=60,env=env)

def run_streaming(command, *, check=True, timeout=None, env=None, heartbeat_interval=None,
                  heartbeat_label="Command", progress_paths=None):
    """Run a command with carriage-return-aware streaming and directory heartbeats.

    Ollama may emit progress updates terminated by CR rather than LF. Read raw
    chunks and split on both separators so updates are handled correctly.
    """
    child_env=os.environ.copy()
    if env: child_env.update(env)
    child_env.setdefault("PYTHONUNBUFFERED","1")
    child_env.setdefault("PYTHONIOENCODING","utf-8")
    proc=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=child_env,
                          bufsize=8192,start_new_session=True)
    if proc.stdout is None:
        raise RuntimeError("Could not capture process output.")
    q=queue.Queue(); captured=[]
    def pump():
        pending=bytearray()
        try:
            while True:
                chunk=proc.stdout.read1(4096)
                if not chunk: break
                pending.extend(chunk)
                while True:
                    split_at=next((i for i,b in enumerate(pending) if b in (10,13)),None)
                    if split_at is None: break
                    separator=pending[split_at]
                    piece=bytes(pending[:split_at+1])
                    del pending[:split_at+1]
                    # Treat CRLF as one line ending, but preserve standalone CR updates.
                    if separator==13 and pending[:1]==b"\n":
                        piece+=b"\n"
                        del pending[:1]
                    q.put(piece)
            if pending: q.put(bytes(pending))
        finally:
            q.put(None)
    reader=threading.Thread(target=pump,daemon=True); reader.start()
    deadline=time.monotonic()+timeout if timeout else None
    last=time.monotonic(); eof=False
    previous_snapshots={}
    try:
        while not eof:
            if deadline and time.monotonic()>=deadline and proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL); proc.wait()
                raise TimeoutError(f"Command timed out after {timeout}s: {' '.join(command)}. Recent output: {redact(''.join(captured)[-3000:])}")
            try: item=q.get(timeout=.5)
            except queue.Empty:
                now=time.monotonic()
                if heartbeat_interval and now-last>=heartbeat_interval and proc.poll() is None:
                    details=[]
                    for path in progress_paths or []:
                        count=size=0
                        if Path(path).exists():
                            for root,dirs,files in os.walk(path,followlinks=False):
                                dirs[:]=[d for d in dirs if not (Path(root)/d).is_symlink()]
                                for name in files:
                                    fp=Path(root)/name
                                    try:
                                        if not fp.is_symlink(): count+=1; size+=fp.stat().st_size
                                    except OSError: pass
                        label=str(path); previous=previous_snapshots.get(label)
                        change=""
                        if previous is not None:
                            delta=size-previous[1]
                            if delta>0: change=f", +{delta/(1024**2):.1f} MiB since last check"
                        details.append(f"{path}: {count} files, {size/(1024**3):.2f} GiB{change}")
                        previous_snapshots[label]=(count,size)
                    elapsed=int(now-(deadline-timeout)) if deadline and timeout else int(now-last)
                    log(f"{heartbeat_label} still running ({elapsed}s elapsed)." + (("\n  "+"\n  ".join(details)) if details else ""))
                    last=now
                continue
            if item is None: eof=True; continue
            piece=item.decode("utf-8",errors="replace")
            safe_piece=redact(piece); captured.append(piece)
            if piece.endswith("\r") and not piece.endswith("\r\n"):
                print("\r"+safe_piece.rstrip("\r"),end="",flush=True)
            else:
                print(safe_piece,end="" if safe_piece.endswith("\n") else "\n",flush=True)
    finally:
        # EOF on stdout can arrive just before the child process exits. Do not
        # terminate a successful Ollama pull during that small shutdown window.
        if proc.poll() is None:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                try: proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
        reader.join(timeout=2)
        proc.stdout.close()
    output=redact("".join(captured))
    result=subprocess.CompletedProcess(command,proc.returncode,output,None)
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n{output[-5000:]}")
    return result

def _gpu_inventory():
    query=["nvidia-smi","--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu","--format=csv,noheader,nounits"]
    try: out=subprocess.run(query,text=True,capture_output=True,timeout=20,check=True).stdout
    except Exception: return []
    rows=[]
    for line in out.splitlines():
        p=[x.strip() for x in line.split(",")]
        if len(p)<7: continue
        try: rows.append({"index":int(p[0]),"name":p[1],"memory_total_mib":int(float(p[2])),
            "memory_free_mib":int(float(p[3])),"memory_used_mib":int(float(p[4])),
            "utilization_percent":int(float(p[5])),"temperature_c":int(float(p[6])) if p[6] not in ("N/A","[Not Supported]") else None})
        except ValueError: pass
    return rows

def hardware_summary():
    inv=_gpu_inventory()
    try:
        import torch
        ti={"version":torch.__version__,"cuda_available":torch.cuda.is_available(),"gpu_count":torch.cuda.device_count(),"cuda_version":torch.version.cuda}
    except Exception as e: ti={"available":False,"error":str(e)}
    return {"platform":platform.platform(),"machine":platform.machine(),"gpu_names":[x["name"] for x in inv],"gpus":inv,"gpu_count":len(inv),"torch":ti}

def default_gpu_list(): return ",".join(str(x["index"]) for x in _gpu_inventory())
def configure_ollama_gpus(gpu_ids=""):
    inv=_gpu_inventory()
    if not inv: raise RuntimeError("No NVIDIA GPUs detected.")
    ids=[int(x.strip()) for x in gpu_ids.split(",") if x.strip()] if gpu_ids.strip() else [x["index"] for x in inv]
    available={x["index"] for x in inv}
    if not ids or len(ids)!=len(set(ids)) or any(x not in available for x in ids): raise ValueError(f"Invalid GPU_IDS; available: {sorted(available)}")
    # CUDA_VISIBLE_DEVICES is inherited by the Ollama daemon. It must be set before server start.
    os.environ["CUDA_VISIBLE_DEVICES"]=",".join(map(str,ids))
    log("Ollama GPU visibility: "+os.environ["CUDA_VISIBLE_DEVICES"])
    return {"gpu_ids":ids,"gpus":[x for x in inv if x["index"] in ids]}

def find_attached_dataset(owner,slug,marker=None):
    exact=INPUT_ROOT/owner/slug
    if exact.is_dir() and (marker is None or (exact/marker).is_file()): return exact
    if not INPUT_ROOT.exists(): return None
    marker_name=marker or "dataset-metadata.json"
    for candidate in INPUT_ROOT.rglob(marker_name):
        parent=candidate.parent
        if parent.name==slug and (parent.parent.name==owner or owner in parent.parts): return parent
    return None

def _sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

def _copy_verified(src,dst,callback=None):
    src,dst=Path(src),Path(dst); size=src.stat().st_size; dst.parent.mkdir(parents=True,exist_ok=True)
    if callback: callback(0,dst,"start")
    if dst.is_symlink(): dst.unlink()
    elif dst.is_file() and dst.stat().st_size==size and _sha256(dst)==_sha256(src):
        if callback: callback(0,dst,"complete")
        return size,False
    tmp=dst.with_name(dst.name+".part"); tmp.unlink(missing_ok=True)
    try:
        with src.open("rb") as a,tmp.open("wb") as b:
            while True:
                chunk=a.read(8*1024*1024)
                if not chunk: break
                b.write(chunk)
                if callback: callback(len(chunk),dst,"progress")
            b.flush(); os.fsync(b.fileno())
        if tmp.stat().st_size!=size: raise RuntimeError("Copy size verification failed: "+src.name)
        tmp.replace(dst)
    except Exception: tmp.unlink(missing_ok=True); raise
    if callback: callback(0,dst,"complete")
    return size,True

def restore_runtime_cache(owner,slug):
    ds=find_attached_dataset(owner,slug,"runtime-manifest.json")
    if not ds: log("No Ollama runtime cache attached; installing/validating runtime for this session."); return False
    meta=json.loads((ds/"runtime-manifest.json").read_text())
    if meta.get("format") not in {RUNTIME_CACHE_FORMAT, "devzonex.ollama-runtime-cache.v1"}: log("Runtime cache format mismatch; skipping."); return False
    binary=ds/"cloudflared"
    if binary.is_file():
        CLOUDFLARED_BIN.parent.mkdir(parents=True, exist_ok=True)
        destination = CLOUDFLARED_BIN
        destination_is_usable = False
        if destination.is_file() and os.access(destination, os.X_OK):
            try:
                check = subprocess.run(
                    [str(destination), "--version"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=15,
                    check=True,
                )
                destination_is_usable = bool(check.stdout.strip())
            except (OSError, subprocess.SubprocessError):
                destination_is_usable = False

        if destination_is_usable:
            log("Existing cloudflared executable is usable; skipping cache overwrite.")
        else:
            # Never write directly over a running executable (Linux ETXTBSY).
            # Validate a side-by-side copy, then atomically replace the path.
            temporary = destination.with_name(
                destination.name + f".restore-{os.getpid()}"
            )
            try:
                shutil.copy2(binary, temporary)
                temporary.chmod(0o755)
                subprocess.run(
                    [str(temporary), "--version"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=15,
                    check=True,
                )
                os.replace(temporary, destination)
                log("Restored cloudflared binary atomically.")
            finally:
                temporary.unlink(missing_ok=True)
    log("Runtime metadata restored. Ollama itself will be installed/validated per Kaggle session.")
    return True

def restore_model_cache(owner,slug,data_dir,workers=8,family=None,variant=None,restore_mode="copy"):
    if restore_mode not in {"copy","symlink"}: raise ValueError("restore_mode must be copy or symlink.")
    ds=find_attached_dataset(owner,slug,"ollama-cache-manifest.json")
    if not ds: log("Ollama model cache not attached; model will be pulled on first launch."); return False
    manifest=json.loads((ds/"ollama-cache-manifest.json").read_text())
    if manifest.get("format") not in {MODEL_CACHE_FORMAT, "devzonex.ollama-model-cache.v1"}: raise RuntimeError("Not a compatible Ollama model-store cache.")
    if manifest.get("model")!=OLLAMA_SOURCE_MODEL: raise RuntimeError("Cache model tag does not match configured source model.")
    entries=manifest.get("files",[])
    if not entries: raise RuntimeError("Ollama model cache manifest is empty.")
    data_dir=Path(data_dir)
    validated=[]
    for item in entries:
        rel=PurePosixPath(item["relative_path"])
        if rel.is_absolute() or ".." in rel.parts or not rel.parts: raise RuntimeError("Unsafe cache path: "+str(rel))
        src=ds/item["dataset_name"]; dst=data_dir.joinpath(*rel.parts); size=int(item["size"]); digest=item["sha256"]
        if not src.is_file() or src.stat().st_size!=size or _sha256(src)!=digest: raise RuntimeError("Cache SHA-256 validation failed: "+item["dataset_name"])
        validated.append((src,dst,size,digest))
    data_dir.mkdir(parents=True,exist_ok=True)
    if restore_mode=="symlink":
        for src,dst,size,digest in validated:
            dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.is_symlink():
                try:
                    if dst.resolve(strict=True)==src.resolve(strict=True): continue
                except OSError: dst.unlink()
            elif dst.is_file() and dst.stat().st_size==size and _sha256(dst)==digest: continue
            elif dst.exists(): raise RuntimeError("Unexpected restore target: "+str(dst))
            dst.symlink_to(src.resolve())
        log("Ollama model cache restored using verified symlinks."); return True
    total=sum(x[2] for x in validated); existing=sum(size for _,dst,size,dig in validated if dst.is_file() and not dst.is_symlink() and dst.stat().st_size==size and _sha256(dst)==dig)
    free=shutil.disk_usage(data_dir).free
    if total-existing>free: raise RuntimeError(f"Insufficient disk for cache restore: need {(total-existing)/1024**3:.2f} GiB, free {free/1024**3:.2f} GiB. Try symlink mode.")
    state={"done":existing,"copied":0,"complete":0,"active":0,"last":0}; lock=threading.Lock(); start=time.monotonic()
    def progress(delta,dst,event):
        with lock:
            if event=="progress": state["done"]+=delta; state["copied"]+=delta
            elif event=="start": state["active"]+=1
            elif event=="complete": state["active"]-=1; state["complete"]+=1
            now=time.monotonic()
            if now-state["last"]>1.5 or state["done"]>=total:
                elapsed=max(now-start,.001); pct=min(100,state["done"]*100/max(total,1))
                print(f"\\r[Ionex Ollama] Restore {state['done']/1024**3:.2f}/{total/1024**3:.2f} GiB ({pct:.1f}%) | {state['complete']}/{len(validated)} files | {state['copied']/1024**2/elapsed:.1f} MiB/s",end="",flush=True); state["last"]=now
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(_copy_verified,s,d,progress) for s,d,_,_ in validated]
            for f in concurrent.futures.as_completed(futures): f.result()
    finally: print(flush=True)
    for src,dst,size,dig in validated:
        if not dst.is_file() or dst.stat().st_size!=size or _sha256(dst)!=dig: raise RuntimeError("Post-copy SHA-256 verification failed: "+str(dst))
    log("Native Ollama model store restored and SHA-256 verified.")
    return True

def install_ollama_if_missing(env=None):
    os.environ["PATH"]="/usr/local/bin:/usr/bin:"+os.environ.get("PATH","")
    binary=shutil.which("ollama")
    if not binary:
        run_streaming(["bash","-lc","curl -fsSL https://ollama.com/install.sh | sh"],timeout=1800,env=env,
                      heartbeat_interval=30,heartbeat_label="Official Ollama installation")
        binary=shutil.which("ollama")
    if not binary: raise RuntimeError("Official Ollama installer did not provide the ollama executable.")
    version=run_command([binary,"--version"],timeout=30,env=env).stdout.strip()
    log("Verified "+version); return version

def _ollama_env(models_dir=None,port=OLLAMA_PORT):
    env=os.environ.copy()
    env.update({"OLLAMA_HOST":f"{OLLAMA_HOST}:{port}","OLLAMA_MODELS":str(Path(models_dir or OLLAMA_MODELS_DIR).resolve()),
                "OLLAMA_NUM_PARALLEL":"1","OLLAMA_MAX_LOADED_MODELS":"1","OLLAMA_CONTEXT_LENGTH":str(OLLAMA_CONTEXT),
                "OLLAMA_SCHED_SPREAD":"1","OLLAMA_FLASH_ATTENTION":"1",
                "OLLAMA_KV_CACHE_TYPE":"q8_0","OLLAMA_KEEP_ALIVE":"30m"})
    return env

def start_ollama_server(models_dir=None,port=OLLAMA_PORT):
    global _OLLAMA_PROCESS
    import requests
    models_dir=Path(models_dir or OLLAMA_MODELS_DIR).resolve(); models_dir.mkdir(parents=True,exist_ok=True)
    env=_ollama_env(models_dir,port)
    try:
        r=requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags",timeout=2)
        if r.ok:
            log("Reusing existing Ollama API. Verify its model-store path before relying on restored cache.")
            return "existing Ollama server"
    except requests.RequestException: pass
    _OLLAMA_PROCESS=subprocess.Popen([shutil.which("ollama") or "ollama","serve"],stdout=open(WORKING/"ollama-server.log","w"),
        stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,env=env,start_new_session=True)
    os.environ.update({k:v for k,v in env.items() if k.startswith("OLLAMA_")})
    log(f"Started official Ollama daemon PID {_OLLAMA_PROCESS.pid} on {OLLAMA_HOST}:{port}.")
    return str(WORKING/"ollama-server.log")

def wait_ollama_health(timeout_seconds=900,port=OLLAMA_PORT):
    import requests
    deadline=time.monotonic()+timeout_seconds; last="no response"
    while time.monotonic()<deadline:
        if _OLLAMA_PROCESS is not None and _OLLAMA_PROCESS.poll() is not None:
            raise RuntimeError("Ollama exited. Inspect /kaggle/working/ollama-server.log.")
        try:
            r=requests.get(f"http://{OLLAMA_HOST}:{port}/api/tags",timeout=5)
            if r.ok: return {"status":"ok","models":r.json().get("models",[])}
            last=f"HTTP {r.status_code}"
        except Exception as e: last=str(e)
        time.sleep(3)
    raise TimeoutError("Ollama health timeout: "+last)

def verify_model(model=OLLAMA_SOURCE_MODEL):
    import requests
    r=requests.get(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/tags",timeout=20); r.raise_for_status()
    rows=r.json().get("models",[])
    found=next((x for x in rows if x.get("name")==model or x.get("name")==model+":latest"),None)
    if not found: raise RuntimeError("Requested Ollama model is not installed: "+model)
    return {"name":found.get("name"),"digest":found.get("digest"),"size":found.get("size"),"details":found.get("details",{})}

def pull_ollama_model(model=OLLAMA_SOURCE_MODEL,models_dir=None):
    if model!=OLLAMA_SOURCE_MODEL: raise ValueError("This launcher is pinned to "+OLLAMA_SOURCE_MODEL)
    env=_ollama_env(models_dir)
    run_streaming(["ollama","pull",model],timeout=7200,env=env,heartbeat_interval=30,
                  heartbeat_label="Ollama model pull",progress_paths=[Path(env["OLLAMA_MODELS"])])
    return verify_model(model)

def run_plan(family,variant,context,vision,gpu_list,data_dir):
    """Ollama preflight equivalent of Strata's plan stage; no model download occurs here."""
    hw=hardware_summary()
    if not hw["gpu_names"]: raise RuntimeError("No NVIDIA GPU detected.")
    if not shutil.which("ollama"): log("Ollama will be installed in the next stage.")
    if family.lower() not in ("qwen","qwen4","qwen4_moe"):
        log("Note: Ollama uses model tags, not Strata family names; the configured model tag is authoritative.")
    global OLLAMA_CONTEXT
    context_aliases = {
        "64k": 65536, "65536": 65536,
        "128k": 131072, "131072": 131072,
        "256k": 262144, "262144": 262144,
    }
    context_key = str(context).strip().lower().replace(" ", "")
    if context_key not in context_aliases:
        raise ValueError("CONTEXT must be one of: '64k', '128k', or '256k'.")
    OLLAMA_CONTEXT = context_aliases[context_key]
    selection=configure_ollama_gpus(gpu_list)
    result={"engine":"Official Ollama","model":OLLAMA_SOURCE_MODEL,
            "context":OLLAMA_CONTEXT,"gpu_selection":selection,"model_store":str(Path(data_dir).resolve()),
            "hardware":hw,"download":"only if model is absent from restored Ollama store"}
    print(json.dumps(result,indent=2)); return json.dumps(result,indent=2)

def generate_api_key():
    """Generate a high-entropy Ollama gateway key using the repo's CLI-style prefix."""
    alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    return "sk-ollama-"+"".join(secrets.choice(alphabet) for _ in range(25))

def ensure_api_key(value=None):
    """Create once, persist securely, and reuse the same key across notebook reruns."""
    existing=""
    if API_KEY_FILE.is_file():
        existing=API_KEY_FILE.read_text(encoding="utf-8").replace(r"\n","").strip()
    key=(value or os.environ.get("OLLAMA_API_KEY") or existing).strip()
    if not key:
        key=generate_api_key()
    API_KEY_FILE.parent.mkdir(parents=True,exist_ok=True)
    API_KEY_FILE.write_text(key+"\n",encoding="utf-8")
    API_KEY_FILE.chmod(0o600)
    os.environ["OLLAMA_API_KEY"]=key
    return key

def _read_key():
    key=os.environ.get("OLLAMA_API_KEY","").replace(r"\n","").strip()
    if not key and API_KEY_FILE.is_file():
        key=API_KEY_FILE.read_text(encoding="utf-8").replace(r"\n","").strip()
    if not key:
        raise RuntimeError("Ollama API key unavailable; launch Ollama first to generate it.")
    return key

def show_api_key():
    """Print the current key for explicit, private user retrieval."""
    key=_read_key()
    print(key,flush=True)
    return key

def _cli():
    import argparse
    parser=argparse.ArgumentParser(description="Ionex Ollama Kaggle helper")
    parser.add_argument("--show-key",action="store_true",help="Print the existing gateway API key")
    args=parser.parse_args()
    if args.show_key:
        show_api_key()
    else:
        parser.print_help()

if __name__=="__main__":
    _cli()

def _session_valid(token):
    expiry=_SESSIONS.get(token)
    if not expiry: return False
    if expiry<=time.time(): _SESSIONS.pop(token,None); return False
    return True

def _gateway_server(ollama_port=OLLAMA_PORT,gateway_port=GATEWAY_PORT):
    """Reuse a healthy gateway; only restart a server owned by this module.

    Never kill an unknown process that happens to own the configured port.
    """
    global _GATEWAY_SERVER
    from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
    from urllib.parse import urlsplit
    import requests, socket

    health_url=f"http://127.0.0.1:{int(gateway_port)}/health"
    try:
        health=requests.get(health_url,timeout=5)
        payload=health.json() if health.ok else {}
    except Exception:
        health=None
        payload={}

    if (health is not None and health.ok and payload.get("status")=="ok"
            and payload.get("engine")=="ollama" and payload.get("model_ready")
            and payload.get("dashboard_proxy") is True and payload.get("dashboard_api_compat") is True):
        log(f"Reusing existing healthy Ollama gateway on 127.0.0.1:{gateway_port}.")
        return _GATEWAY_SERVER

    # After importlib.reload(), the module global is reset but the old
    # serve_forever thread can still own this port. Recover only a server
    # created by this helper (named thread + bound serve_forever target +
    # exact loopback address/port); never stop an unrelated listener.
    owned_server = _GATEWAY_SERVER
    owned_thread = None
    if owned_server is None:
        for candidate in threading.enumerate():
            if candidate.name != "ollama-auth-gateway" or not candidate.is_alive():
                continue
            target = getattr(candidate, "_target", None)
            candidate_server = getattr(target, "__self__", None)
            if (isinstance(candidate_server, ThreadingHTTPServer)
                    and candidate_server.server_address[0] == "127.0.0.1"
                    and int(candidate_server.server_address[1]) == int(gateway_port)):
                owned_server = candidate_server
                owned_thread = candidate
                break

    if owned_server is not None:
        log(f"Refreshing stale helper-owned gateway on port {gateway_port}.")
        try:
            owned_server.shutdown()
        finally:
            owned_server.server_close()
        if owned_thread is not None:
            owned_thread.join(timeout=5)
            if owned_thread.is_alive():
                raise RuntimeError(
                    f"Old helper-owned gateway thread on port {gateway_port} did not stop; "
                    "refusing to start a competing listener."
                )
        _GATEWAY_SERVER=None

    # A listener we cannot prove is owned by this helper must never be killed.
    probe=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    try:
        occupied=probe.connect_ex(("127.0.0.1",int(gateway_port)))==0
    finally:
        probe.close()
    if occupied:
        detail=f"HTTP {health.status_code}" if health is not None else "no valid Ollama gateway health response"
        raise RuntimeError(
            f"Port {gateway_port} is already occupied, but its /health endpoint is not a healthy "
            f"Ollama gateway ({detail}). The process is not owned by this helper, so it was not killed. "
            "Inspect the listener or restart the Kaggle runtime if it is stale."
        )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def send_json(self,status,data):
            raw=json.dumps(data).encode(); self.send_response(status); self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(raw))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(raw)
        def do_GET(self): self.route()
        def do_POST(self): self.route()
        def do_HEAD(self): self.route()
        def route(self):
            path=urlsplit(self.path).path
            if path=="/health":
                try:
                    r=requests.get(f"http://{OLLAMA_HOST}:{ollama_port}/api/tags",timeout=5)
                    if not r.ok:
                        self.send_json(503,{"status":"unavailable","model_ready":False,"engine":"ollama"})
                    else:
                        tags=r.json().get("models",[])
                        ready=any(x.get("name") in (OLLAMA_SOURCE_MODEL,OLLAMA_SOURCE_MODEL+":latest") for x in tags)
                        ps=requests.get(f"http://{OLLAMA_HOST}:{ollama_port}/api/ps",timeout=5)
                        running=ps.json().get("models",[]) if ps.ok else []
                        active=any(x.get("name") in (OLLAMA_SOURCE_MODEL,OLLAMA_SOURCE_MODEL+":latest") for x in running)
                        self.send_json(200,{"status":"ok","model_ready":ready,"loaded":active,"engine":"ollama","dashboard_proxy":True,"dashboard_api_compat":True})
                except Exception as e: self.send_json(503,{"status":"unavailable","error":str(e)[:200]})
                return
            if path=="/dashboard/login" and self.command=="POST":
                try: key=json.loads(self.rfile.read(int(self.headers.get("Content-Length","0")) or 0)).get("api_key","")
                except Exception: key=""
                if not isinstance(key,str) or not secrets.compare_digest(key,_read_key()): self.send_json(401,{"error":"Invalid API key"}); return
                token=secrets.token_urlsafe(32); _SESSIONS[token]=time.time()+_SESSION_TTL
                self.send_json(200,{"token":token,"expires_in":_SESSION_TTL}); return
            # Reuse the existing public gateway tunnel for the dashboard.
            # Strip /dashboard before forwarding to the local FastAPI app on :8081.
            if (path=="/dashboard" or path.startswith("/dashboard/")
                    or path.startswith("/api/")):
                # Support both the canonical /dashboard/api/... path and
                # older cached frontends that call /api/... directly.
                if path=="/dashboard" or path.startswith("/dashboard/"):
                    dashboard_path=self.path[len("/dashboard"):] or "/"
                else:
                    dashboard_path=self.path
                if dashboard_path.startswith("?"): dashboard_path="/"+dashboard_path
                length=int(self.headers.get("Content-Length","0") or 0)
                if length>20*1024*1024:
                    self.send_json(413,{"error":"Dashboard request too large"}); return
                body=self.rfile.read(length) if length else None
                headers={k:v for k,v in self.headers.items()
                         if k.lower() not in ("host","content-length","connection","transfer-encoding")}
                headers["X-Forwarded-Prefix"]="/dashboard"
                upstream=None
                try:
                    upstream=requests.request(
                        self.command,
                        "http://127.0.0.1:8081"+dashboard_path,
                        headers=headers,
                        data=body,
                        stream=True,
                        timeout=(15,None),
                        allow_redirects=False,
                    )
                    self.send_response(upstream.status_code)
                    for k,v in upstream.headers.items():
                        if k.lower() not in ("connection","content-length","transfer-encoding","keep-alive"):
                            self.send_header(k,v)
                    self.send_header("Connection","close")
                    self.end_headers()
                    if self.command!="HEAD":
                        for chunk in upstream.iter_content(65536):
                            if chunk:
                                self.wfile.write(chunk)
                                self.wfile.flush()
                except Exception as e:
                    try: self.send_json(502,{"error":{"message":"Dashboard upstream unavailable: "+str(e)[:200]}})
                    except Exception: pass
                finally:
                    if upstream is not None:
                        upstream.close()
                return
            if not path.startswith("/v1/"): self.send_json(404,{"error":"Not found"}); return
            auth=self.headers.get("Authorization",""); supplied=auth[7:] if auth.startswith("Bearer ") else ""
            if not supplied or not secrets.compare_digest(supplied,_read_key()):
                self.send_json(401,{"error":{"message":"Unauthorized","type":"authentication_error"}}); return
            if path not in ("/v1/models","/v1/chat/completions","/v1/completions","/v1/embeddings"):
                self.send_json(404,{"error":"Unsupported endpoint"}); return
            length=int(self.headers.get("Content-Length","0") or 0)
            if length>20*1024*1024: self.send_json(413,{"error":"Request too large"}); return
            body=self.rfile.read(length) if length else None
            headers={k:v for k,v in self.headers.items() if k.lower() not in ("host","authorization","content-length","connection","transfer-encoding")}
            try:
                upstream=requests.request(self.command,f"http://{OLLAMA_HOST}:{ollama_port}{self.path}",headers=headers,data=body,
                    stream=True,timeout=(15,None),allow_redirects=False)
                self.send_response(upstream.status_code)
                for k,v in upstream.headers.items():
                    if k.lower() not in ("connection","content-length","transfer-encoding","keep-alive"): self.send_header(k,v)
                self.send_header("Connection","close"); self.end_headers()
                for chunk in upstream.iter_content(65536):
                    if chunk: self.wfile.write(chunk); self.wfile.flush()
                upstream.close()
            except Exception as e:
                try: self.send_json(502,{"error":{"message":"Ollama upstream unavailable: "+str(e)[:200]}})
                except Exception: pass
    try:
        server=ThreadingHTTPServer(("127.0.0.1",int(gateway_port)),Handler)
    except OSError as exc:
        # Close the small race where another healthy launcher bound the port
        # after our initial health/socket checks.
        try:
            health=requests.get(health_url,timeout=5)
            payload=health.json() if health.ok else {}
            if (health.ok and payload.get("status")=="ok" and payload.get("engine")=="ollama" and payload.get("model_ready") and payload.get("dashboard_api_compat") is True):
                log(f"Another launcher started a healthy gateway on port {gateway_port}; reusing it.")
                return _GATEWAY_SERVER
        except Exception:
            pass
        raise RuntimeError(
            f"Could not bind Ollama gateway to port {gateway_port}: {exc}. "
            "The port became occupied during startup; no process was killed."
        ) from exc
    server.daemon_threads=True
    threading.Thread(target=server.serve_forever,daemon=True,name="ollama-auth-gateway").start()
    log(f"Started authenticated Ollama gateway on 127.0.0.1:{gateway_port}.")
    return server

def launch_ollama(family,variant,context,vision,gpu_list,data_dir,gateway_port=GATEWAY_PORT,
                  cache_owner=None,cache_slug=None,restore_mode="copy",workers=8):
    global _GATEWAY_SERVER
    import requests
    configure_ollama_gpus(gpu_list)
    start_ollama_server(data_dir)
    wait_ollama_health()
    log("Ollama daemon is healthy; restoring the native model cache now.")
    cache_restored=False
    if cache_owner and cache_slug:
        cache_restored=restore_model_cache(
            cache_owner,cache_slug,data_dir,workers=workers,
            family=family,variant=variant,restore_mode=restore_mode,
        )
    log("Model cache restored: "+str(cache_restored))
    tags=requests.get(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/tags",timeout=20).json().get("models",[])
    installed=[x.get("name","") for x in tags]
    if not any(x==OLLAMA_SOURCE_MODEL or x.startswith(OLLAMA_SOURCE_MODEL+":") for x in installed):
        pull_ollama_model(OLLAMA_SOURCE_MODEL,data_dir)
    else: log("Pinned Qwen source model is available; skipping model pull.")
    log(f"Using source model tag directly with Ollama daemon context length {OLLAMA_CONTEXT}.")
    ensure_api_key()
    _GATEWAY_SERVER=_gateway_server(OLLAMA_PORT,gateway_port)
    for _ in range(20):
        try:
            r=requests.get(f"http://127.0.0.1:{gateway_port}/health",timeout=3)
            if r.ok: break
        except Exception: pass
        time.sleep(.5)
    else: raise RuntimeError("Authenticated Ollama gateway failed health check.")
    return f"Official Ollama launched; authenticated gateway on 127.0.0.1:{gateway_port}"

def wait_health(timeout_seconds=900):
    import requests
    deadline=time.monotonic()+timeout_seconds; last="no response"
    while time.monotonic()<deadline:
        try:
            r=requests.get(f"http://127.0.0.1:{GATEWAY_PORT}/health",timeout=5)
            if r.ok and r.json().get("model_ready"): return {"loaded":bool(r.json().get("loaded")),"model_ready":True,"api_key":True,"model":OLLAMA_SOURCE_MODEL,"status":"ok"}
            last=f"HTTP {r.status_code}"
        except Exception as e: last=str(e)
        time.sleep(3)
    raise TimeoutError("Ollama gateway did not become healthy: "+last)

def install_cloudflared_if_missing():
    os.environ["PATH"]=str(CLOUDFLARED_BIN.parent)+":"+os.environ.get("PATH","")
    if shutil.which("cloudflared"):
        run_command(["cloudflared","--version"],timeout=60); return
    machine=platform.machine().lower()
    asset={"x86_64":"cloudflared-linux-amd64","amd64":"cloudflared-linux-amd64","aarch64":"cloudflared-linux-arm64","arm64":"cloudflared-linux-arm64"}.get(machine)
    if not asset: raise RuntimeError("Unsupported cloudflared architecture: "+machine)
    CLOUDFLARED_BIN.parent.mkdir(parents=True,exist_ok=True)
    run_command(["curl","-fL","--retry","3",f"https://github.com/cloudflare/cloudflared/releases/latest/download/{asset}","-o",str(CLOUDFLARED_BIN)],timeout=600)
    CLOUDFLARED_BIN.chmod(0o755); run_command([str(CLOUDFLARED_BIN),"--version"],timeout=60)

def _extract_tunnel_url(text):
    """Extract the ephemeral Quick Tunnel hostname from cloudflared output."""
    match = re.search(r"https://[A-Za-z0-9-]+\.trycloudflare\.com", text)
    return match.group(0) if match else None

def start_quick_tunnel(existing_url=None, log_path=None):
    """Start/reuse a Quick Tunnel, capture its URL, then verify its public health."""
    global _CLOUDFLARED_PROCESS
    import requests

    local_health_url = f"http://127.0.0.1:{GATEWAY_PORT}/health"
    try:
        local_response = requests.get(local_health_url, timeout=8)
        if not local_response.ok:
            raise RuntimeError(f"Local gateway health returned HTTP {local_response.status_code}.")
    except Exception as exc:
        raise RuntimeError(f"Gateway health failed; refusing to start Cloudflare tunnel: {exc}") from exc

    # Reuse a caller-supplied URL only when it still reaches this gateway.
    if existing_url:
        candidate = existing_url.rstrip("/")
        try:
            response = requests.get(candidate + "/health", timeout=12)
            if response.ok:
                log("Reusing the supplied healthy Cloudflare URL: " + candidate)
                return candidate
        except Exception:
            pass
        log("Supplied Cloudflare URL is stale; starting a new Quick Tunnel.")

    install_cloudflared_if_missing()
    log_path = Path(log_path or (WORKING / "cloudflared-ollama.log"))
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Reuse the URL from a previous cloudflared process/log if it is still live.
    if log_path.exists():
        previous = _extract_tunnel_url(log_path.read_text(encoding="utf-8", errors="replace"))
        if previous:
            try:
                response = requests.get(previous + "/health", timeout=8)
                if response.ok:
                    log("Reusing URL from the existing Cloudflare log: " + previous)
                    return previous
            except Exception:
                pass

    # Match the original Strata Quick Tunnel launch command.
    with log_path.open("w", encoding="utf-8") as output:
        _CLOUDFLARED_PROCESS = subprocess.Popen(
            [
                str(CLOUDFLARED_BIN), "tunnel", "--no-autoupdate",
                "--url", f"http://127.0.0.1:{GATEWAY_PORT}",
            ],
            stdout=output,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            text=True,
        )

    # Stage 1: wait only for cloudflared to print/register its public URL.
    url_deadline = time.monotonic() + 120
    tunnel_url = None
    while time.monotonic() < url_deadline:
        if _CLOUDFLARED_PROCESS.poll() is not None:
            details = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError("cloudflared exited before publishing a Quick Tunnel URL:\n" + details)
        try:
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log_text = ""
        tunnel_url = _extract_tunnel_url(log_text)
        if tunnel_url:
            log("Cloudflare Quick Tunnel URL detected: " + tunnel_url)
            break
        time.sleep(2)

    if not tunnel_url:
        details = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise TimeoutError("cloudflared did not publish a trycloudflare.com URL within 120 seconds:\n" + details)

    # Stage 2: URL capture is complete; independently retry the public health check.
    health_deadline = time.monotonic() + 120
    last_health = "no public response yet"
    while time.monotonic() < health_deadline:
        if _CLOUDFLARED_PROCESS.poll() is not None:
            details = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError("cloudflared exited during public health verification:\n" + details)
        try:
            response = requests.get(tunnel_url + "/health", timeout=10)
            if response.ok:
                try:
                    payload = response.json()
                except Exception:
                    payload = {}
                if payload.get("status") in (None, "ok"):
                    log("Cloudflare tunnel public health verified: " + tunnel_url)
                    return tunnel_url
                last_health = f"HTTP {response.status_code}; body={payload}"
            else:
                last_health = f"HTTP {response.status_code}"
        except Exception as exc:
            last_health = str(exc)
        time.sleep(3)

    details = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    raise TimeoutError(
        f"Quick Tunnel URL was captured ({tunnel_url}) but public /health did not pass within 120 seconds. "
        f"Last check: {last_health}\nCloudflared log:\n{details}"
    )

def verify_public_endpoint(public_url,expected_model=OLLAMA_SOURCE_MODEL):
    """Verify auth and public inference using SSE so Cloudflare receives streamed bytes."""
    import requests
    base=public_url.rstrip("/")
    unauth=requests.get(base+"/v1/models",timeout=20)
    if unauth.status_code not in (401,403):
        raise RuntimeError(f"Public endpoint did not reject unauthenticated access: HTTP {unauth.status_code}")
    headers={"Authorization":"Bearer "+_read_key(),"Content-Type":"application/json"}
    r=requests.get(base+"/v1/models",headers=headers,timeout=30)
    r.raise_for_status()
    ids=[x.get("id") for x in r.json().get("data",[]) if isinstance(x,dict)]
    model=expected_model if expected_model in ids else (expected_model+":latest" if expected_model+":latest" in ids else None)
    if not model:
        raise RuntimeError("Expected model not advertised by Ollama gateway: "+str(ids))

    payload={
        "model":model,
        "messages":[{"role":"user","content":"Reply exactly: Ollama connection working."}],
        "think":False,
        "reasoning_effort":"none",
        "max_tokens":128,
        "stream":True,
    }
    first_byte_at=None
    answer_parts=[]
    reasoning_parts=[]
    with requests.post(base+"/v1/chat/completions",headers=headers,json=payload,
                       stream=True,timeout=(20,600)) as chat:
        chat.raise_for_status()
        for raw_line in chat.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            if first_byte_at is None:
                first_byte_at=time.monotonic()
            line=raw_line.strip()
            if line.startswith("data:"):
                line=line[5:].strip()
            if line=="[DONE]":
                break
            try:
                event=json.loads(line)
            except (TypeError,ValueError):
                continue
            choices=event.get("choices",[])
            if not choices:
                continue
            delta=choices[0].get("delta",{}) or {}
            content=delta.get("content")
            reasoning=delta.get("reasoning") or delta.get("reasoning_content")
            if isinstance(content,str) and content:
                answer_parts.append(content)
                print(content,end="",flush=True)
            if isinstance(reasoning,str) and reasoning:
                reasoning_parts.append(reasoning)

    answer="".join(answer_parts)
    reasoning="".join(reasoning_parts)
    if not answer:
        raise RuntimeError(
            "Public streaming generation returned no final content. "
            "Reasoning received: "+str(bool(reasoning))+
            ". Check Ollama thinking/template behavior."
        )
    print("\\nAuthenticated streaming test: PASS")
    print("OpenCode base URL:",base+"/v1")
    return {
        "model_id":model,
        "url":base,
        "unauthenticated_status":unauth.status_code,
        "authenticated_status":200,
        "streaming":True,
        "first_event_received":first_byte_at is not None,
    }

def _write_dataset_metadata(stage,username,slug,title,description):
    (stage/"dataset-metadata.json").write_text(json.dumps({"title":title,"id":username+"/"+slug,"licenses":[{"name":"other"}],
        "description":description+" Model files retain upstream license terms. Private by default."},indent=2)+"\n")

def _clean_stage(stage):
    if Path(stage).exists(): shutil.rmtree(stage)
    Path(stage).mkdir(parents=True,exist_ok=True)

def _upload_create_or_version(stage,username,slug,env,message):
    cmd=["kaggle","datasets","create","-p",str(stage),"--dir-mode","skip"]
    r=run_streaming(cmd,timeout=7200,env=env,check=False,heartbeat_interval=30,heartbeat_label="Kaggle dataset upload")
    low=(r.stdout or "").lower()
    conflict=any(x in low for x in ("already in use by a dataset","duplicate slug","slug is already taken","dataset already exists")) or ("requested slug" in low and "already" in low)
    if r.returncode==0 and not conflict: log("Kaggle dataset upload submitted."); return
    if not conflict: raise RuntimeError("Kaggle dataset creation failed: "+(r.stdout or "")[-4000:])
    v=run_streaming(["kaggle","datasets","version","-p",str(stage),"-m",message,"--dir-mode","skip"],timeout=7200,env=env,check=False,heartbeat_interval=30,heartbeat_label="Kaggle dataset version upload")
    if v.returncode: raise RuntimeError("Kaggle dataset version failed: "+(v.stdout or "")[-4000:])
    log("New private Kaggle dataset version submitted.")

def upload_model_cache(data_dir,username,slug,family,variant,env,license_confirmed,force=False):
    if not license_confirmed: log("Model upload skipped: confirm license/private storage first."); return False
    root=Path(data_dir)
    if not (root/"manifests").is_dir() or not (root/"blobs").is_dir(): raise RuntimeError("OLLAMA_MODELS must contain manifests/ and blobs/.")
    files=sorted(p for p in root.rglob("*") if p.is_file())
    if not files: raise RuntimeError("No native Ollama model-store files found.")
    stage=WORKING/"ollama-model-dataset-stage"; _clean_stage(stage); entries=[]
    for i,p in enumerate(files,1):
        rel=p.relative_to(root).as_posix(); name=f"{i:05d}__"+re.sub(r"[^A-Za-z0-9._-]+","__",rel.replace("/","__"))
        (stage/name).symlink_to(p.resolve())
        entries.append({"dataset_name":name,"relative_path":rel,"size":p.stat().st_size,"sha256":_sha256(p)})
    manifest={"format":MODEL_CACHE_FORMAT,"model":OLLAMA_SOURCE_MODEL,"files":entries,"total_bytes":sum(x["size"] for x in entries)}
    (stage/"ollama-cache-manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    _write_dataset_metadata(stage,username,slug,"Ionex Ollama Model Cache","Private native Ollama manifests and blobs.")
    attached=find_attached_dataset(username,slug,"ollama-cache-manifest.json")
    if attached and not force:
        try:
            old=json.loads((attached/"ollama-cache-manifest.json").read_text())
            if old==manifest: log("Ollama cache unchanged; skipping upload."); return False
        except Exception: pass
    _upload_create_or_version(stage,username,slug,env,"Update Ollama model cache: "+OLLAMA_SOURCE_MODEL)
    return True

def upload_runtime_cache(username,slug,env,force=False):
    stage=WORKING/"ollama-runtime-dataset-stage"; _clean_stage(stage)
    install_cloudflared_if_missing()
    cloud=shutil.which("cloudflared") or str(CLOUDFLARED_BIN)
    try: version=subprocess.run([cloud,"--version"],text=True,capture_output=True,timeout=30).stdout.strip()
    except Exception: version=None
    meta={"format":RUNTIME_CACHE_FORMAT,"python":platform.python_version(),"machine":platform.machine(),
          "ollama_version":subprocess.run(["ollama","--version"],text=True,capture_output=True,timeout=30).stdout.strip(),
          "gpu_names":hardware_summary()["gpu_names"],"cloudflared_version":version,
          "note":"Ollama is installed per Kaggle session; only portable metadata and cloudflared are cached."}
    (stage/"runtime-manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    if Path(cloud).is_file(): shutil.copy2(cloud,stage/"cloudflared"); (stage/"cloudflared").chmod(0o755)
    _write_dataset_metadata(stage,username,slug,"Ionex Ollama Runtime Cache","Portable Ollama runtime metadata and cloudflared binary.")
    attached=find_attached_dataset(username,slug,"runtime-manifest.json")
    if attached and not force:
        try:
            if json.loads((attached/"runtime-manifest.json").read_text())==meta: log("Runtime cache unchanged; skipping upload."); return False
        except Exception: pass
    _upload_create_or_version(stage,username,slug,env,"Update Ollama runtime cache")
    return True

def opencode_config_snippet(public_url,model_id=OLLAMA_SOURCE_MODEL):
    provider={"name":"Ionex Ollama","package":"@opencode/ai/providers/openai-compatible",
        "settings":{"baseURL":public_url.rstrip("/")+"/v1","apiKey":"{env:OLLAMA_API_KEY}","timeout":600000},
        "models":{model_id:{"name":"Qwen4 35B-A3B Q4_K_M (256K context)","modelID":model_id,
            "capabilities":{"tools":True,"input":["text"],"output":["text"]},
            "limit":{"context":OLLAMA_CONTEXT,"output":4096}}}}
    return json.dumps({"$schema":"https://opencode.ai/config.json","model":"ollama-kaggle/"+model_id,
        "providers":{"ollama-kaggle":provider}},indent=2)

def stop_ollama():
    global _OLLAMA_PROCESS,_GATEWAY_SERVER,_CLOUDFLARED_PROCESS
    if _CLOUDFLARED_PROCESS is not None and _CLOUDFLARED_PROCESS.poll() is None:
        _CLOUDFLARED_PROCESS.terminate()
    if _GATEWAY_SERVER is not None: _GATEWAY_SERVER.shutdown(); _GATEWAY_SERVER.server_close(); _GATEWAY_SERVER=None
    if _OLLAMA_PROCESS is not None and _OLLAMA_PROCESS.poll() is None: _OLLAMA_PROCESS.terminate()
    log("Ollama gateway/server/tunnel stop requested.")
