from __future__ import annotations

import asyncio
import hmac
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import psutil
import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

OLLAMA = os.environ.get("DASHBOARD_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
API_KEY_FILE = Path("/tmp/ollama_api_key")
DEFAULT_MODEL = os.environ.get("DASHBOARD_MODEL", "qwen4:35b-a3b-q4_K_M")
JOBS: dict[str, dict[str, Any]] = {}
WEB_DIST = Path(__file__).parent / "web" / "dist"
app = FastAPI(title="Ionex AI Control Center", docs_url=None, redoc_url=None)
app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="dashboard-assets")

def _secret() -> str:
    value = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not value and API_KEY_FILE.is_file():
        value = API_KEY_FILE.read_text(encoding="utf-8").strip()
    return value

def _auth(authorization: str | None) -> None:
    expected = _secret()
    supplied = (authorization or "").removeprefix("Bearer ").strip()
    if not expected or not supplied or not hmac.compare_digest(expected, supplied):
        raise HTTPException(status_code=401, detail="Unauthorized")

def _ollama(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, OLLAMA + path, timeout=kwargs.pop("timeout", 30), **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail="Ollama request failed: " + str(exc)) from exc

def _gpu_stats():
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=8, check=True).stdout
        rows = []
        for line in output.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 7:
                continue
            total, used = int(float(p[2])), int(float(p[3]))
            rows.append({"index": int(p[0]), "name": p[1], "memory_total": total, "memory_used": used,
                         "memory_percent": round(used * 100 / max(total, 1), 1),
                         "utilization": int(float(p[4])), "temperature": int(float(p[5])),
                         "power_w": round(float(p[6]), 1) if p[6] not in ("N/A", "[Not Supported]") else None})
        return rows
    except Exception:
        return []

def _system_stats():
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/kaggle/working" if Path("/kaggle/working").exists() else "/")
    return {
        "cpu": {"percent": psutil.cpu_percent(interval=0.15), "count": psutil.cpu_count()},
        "memory": {"percent": mem.percent, "used_gb": round(mem.used / 1024**3, 1), "total_gb": round(mem.total / 1024**3, 1)},
        "disk": {"percent": disk.percent, "used_gb": round(disk.used / 1024**3, 1), "total_gb": round(disk.total / 1024**3, 1)},
    }

def _status():
    try:
        tags = _ollama("GET", "/api/tags", timeout=5).json().get("models", [])
        ps = _ollama("GET", "/api/ps", timeout=5).json().get("models", [])
        active = ps[0].get("name") if ps else None
        return {"ok": True, "model": active or (tags[0].get("name") if tags else "No model installed")}
    except HTTPException:
        return {"ok": False, "model": "Ollama unavailable"}

class ModelRequest(BaseModel):
    model: str

class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, str]]
    options: dict[str, Any] = {}

@app.get("/")
def home():
    index = WEB_DIST / "index.html"
    if not index.is_file():
        raise HTTPException(status_code=503, detail="Dashboard frontend is not built. Run npm run build in dashboard/web.")
    return FileResponse(index)

@app.get("/api/status")
def status(authorization: str | None = Header(default=None)):
    _auth(authorization)
    return {**_system_stats(), "gpus": _gpu_stats(), "ollama": _status()}

@app.get("/api/models")
def models(authorization: str | None = Header(default=None)):
    _auth(authorization)
    rows = _ollama("GET", "/api/tags").json().get("models", [])
    return {"models": [{"name": x.get("name"), "size_gb": round(x.get("size", 0) / 1024**3, 1)} for x in rows]}

@app.get("/api/capabilities")
def capabilities(model: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    data = _ollama("POST", "/api/show", json={"name": model}).json()
    info = data.get("model_info", {})
    keys = [str(k).lower() for k in info]
    mtp = any(("mtp" in k or "draft" in k) for k in keys)
    return {"mtp_supported": mtp, "native_context": next((v for k, v in info.items() if str(k).endswith(".context_length")), None)}

@app.post("/api/models/pull")
def pull(body: ModelRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    job = uuid.uuid4().hex[:10]
    JOBS[job] = {"status": "queued", "progress": "Waiting for Ollama"}

    def work():
        JOBS[job]["status"] = "running"
        try:
            with requests.post(OLLAMA + "/api/pull", json={"name": body.model, "stream": True}, stream=True, timeout=(15, 7200)) as r:
                r.raise_for_status()
                for line in r.iter_lines():
                    if line:
                        data = json.loads(line)
                        JOBS[job]["progress"] = data.get("status", "Downloading")
                        if data.get("total"):
                            JOBS[job]["progress"] += " · " + str(round(data.get("completed", 0) * 100 / data["total"])) + "%"
            JOBS[job]["status"] = "done"
        except Exception as exc:
            JOBS[job].update(status="error", progress=str(exc)[:300])
    threading.Thread(target=work, daemon=True).start()
    return {"job": job}

@app.get("/api/jobs/{job}")
def job_status(job: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    if job not in JOBS:
        raise HTTPException(404, "Job not found")
    return JOBS[job]

@app.post("/api/models/delete")
def delete_model(body: ModelRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    _ollama("DELETE", "/api/delete", json={"name": body.model}, timeout=120)
    return {"deleted": body.model}

@app.post("/api/models/load")
def load_model(body: ModelRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    _ollama("POST", "/api/generate", json={"model": body.model, "prompt": "", "stream": False, "keep_alive": "30m"}, timeout=900)
    return {"loaded": body.model}

@app.post("/api/models/unload")
def unload_model(body: ModelRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    _ollama("POST", "/api/generate", json={"model": body.model, "prompt": "", "stream": False, "keep_alive": 0}, timeout=120)
    return {"unloaded": body.model}

@app.post("/api/chat")
def chat(body: ChatRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    allowed = {"num_ctx", "temperature", "top_p", "top_k"}
    options = {k: v for k, v in body.options.items() if k in allowed}
    def stream():
        try:
            with requests.post(OLLAMA + "/api/chat",
                json={"model": body.model, "messages": body.messages, "stream": True, "options": options},
                stream=True, timeout=(15, 3600)) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line:
                        yield line + b"\n"
        except Exception as exc:
            yield (json.dumps({"error": str(exc)}) + "\n").encode()
    return StreamingResponse(stream(), media_type="application/x-ndjson")

