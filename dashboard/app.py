from __future__ import annotations

import hmac
import json
import os
import sqlite3
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import psutil
import requests
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

OLLAMA = os.environ.get("DASHBOARD_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
API_KEY_FILE = Path("/tmp/ollama_api_key")
DEFAULT_MODEL = os.environ.get("DASHBOARD_MODEL", "qwen4:35b-a3b-q4_K_M")
USAGE_DB = Path("/kaggle/working/ionex_usage.sqlite3") if Path("/kaggle/working").exists() else Path("/tmp/ionex_usage.sqlite3")
JOBS: dict[str, dict[str, Any]] = {}
WEB_DIST = Path(__file__).parent / "web" / "dist"
app = FastAPI(title="Ionex AI Control Center", docs_url=None, redoc_url=None)
ASSETS_DIR = WEB_DIST / "assets"
# Do not let a missing Vite build directory crash FastAPI during import.
# The homepage returns a clear 503 until the frontend build is available.
if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="dashboard-assets")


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


def _db():
    USAGE_DB.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(USAGE_DB)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS requests (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        model TEXT NOT NULL,
        created_at REAL NOT NULL,
        prompt_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        prompt_tps REAL,
        generation_tps REAL,
        duration REAL NOT NULL DEFAULT 0
    )""")
    conn.commit()
    return conn


def _record_usage(session_id: str, model: str, created_at: float, prompt_tokens: int,
                  output_tokens: int, prompt_tps: float | None, generation_tps: float | None,
                  duration: float) -> None:
    try:
        with _db() as conn:
            conn.execute(
                "INSERT INTO requests(session_id,model,created_at,prompt_tokens,output_tokens,prompt_tps,generation_tps,duration) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, model, created_at, prompt_tokens, output_tokens, prompt_tps, generation_tps, duration),
            )
    except sqlite3.Error:
        pass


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
            rows.append({
                "index": int(p[0]), "name": p[1], "memory_total": total, "memory_used": used,
                "memory_percent": round(used * 100 / max(total, 1), 1),
                "utilization": int(float(p[4])), "temperature": int(float(p[5])) if p[5] not in ("N/A", "[Not Supported]") else None,
                "power_w": round(float(p[6]), 1) if p[6] not in ("N/A", "[Not Supported]") else None,
            })
        return rows
    except Exception:
        return []


def _system_stats():
    mem = psutil.virtual_memory()
    disk_path = "/kaggle/working" if Path("/kaggle/working").exists() else "/"
    disk = psutil.disk_usage(disk_path)
    io = psutil.disk_io_counters()
    return {
        "cpu": {"percent": psutil.cpu_percent(interval=0.15), "count": psutil.cpu_count()},
        "memory": {"percent": mem.percent, "used_gb": round(mem.used / 1024**3, 1), "total_gb": round(mem.total / 1024**3, 1)},
        "disk": {
            "percent": disk.percent, "used_gb": round(disk.used / 1024**3, 1), "total_gb": round(disk.total / 1024**3, 1),
            "read_bytes": io.read_bytes if io else None, "write_bytes": io.write_bytes if io else None,
            "read_count": io.read_count if io else None, "write_count": io.write_count if io else None,
        },
    }


def _status():
    try:
        tags = _ollama("GET", "/api/tags", timeout=5).json().get("models", [])
        running = _ollama("GET", "/api/ps", timeout=5).json().get("models", [])
        active = running[0].get("name") if running else None
        return {"ok": True, "model": active or (tags[0].get("name") if tags else "No model installed")}
    except HTTPException:
        return {"ok": False, "model": "Ollama unavailable"}


class ModelRequest(BaseModel):
    model: str


class LoadRequest(ModelRequest):
    keep_alive: str | int = "30m"


class ChatRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    options: dict[str, Any] = Field(default_factory=dict)
    session_id: str = "default"


@app.get("/")
def home(request: Request):
    index = WEB_DIST / "index.html"
    if not index.is_file() or not ASSETS_DIR.is_dir():
        raise HTTPException(
            status_code=503,
            detail="Dashboard frontend build is incomplete. Run npm run build in dashboard/web and verify dist/index.html plus dist/assets/.",
        )
    if request.headers.get("x-forwarded-prefix") == "/dashboard":
        html = index.read_text(encoding="utf-8")
        html = html.replace('src="/assets/', 'src="/dashboard/assets/')
        html = html.replace('href="/assets/', 'href="/dashboard/assets/')
        prefix_script = """<script>
        (() => {
          const originalFetch = window.fetch.bind(window);
          window.fetch = (input, init) => {
            if (typeof input === "string" && input.startsWith("/api/")) {
              input = "/dashboard" + input;
            }
            return originalFetch(input, init);
          };
        })();
        </script>"""
        html = html.replace("</head>", prefix_script + "</head>")
        return HTMLResponse(html)
    return FileResponse(index)


@app.get("/api/status")
def status(authorization: str | None = Header(default=None)):
    _auth(authorization)
    return {**_system_stats(), "gpus": _gpu_stats(), "ollama": _status()}


@app.get("/api/runtime")
def runtime(authorization: str | None = Header(default=None)):
    _auth(authorization)
    rows = _ollama("GET", "/api/ps").json().get("models", [])
    return {"instances": [{
        "name": x.get("name"), "model": x.get("model"), "size_gb": round(x.get("size", 0) / 1024**3, 2),
        "vram_gb": round(x.get("size_vram", 0) / 1024**3, 2),
        "context_length": x.get("context_length"), "expires_at": x.get("expires_at"),
        "details": x.get("details", {}),
    } for x in rows]}


@app.get("/api/models")
def models(authorization: str | None = Header(default=None)):
    _auth(authorization)
    rows = _ollama("GET", "/api/tags").json().get("models", [])
    return {"models": [{
        "name": x.get("name"), "size_gb": round(x.get("size", 0) / 1024**3, 2),
        "modified_at": x.get("modified_at"), "digest": x.get("digest"),
        "details": x.get("details", {}),
    } for x in rows]}


@app.get("/api/capabilities")
def capabilities(model: str, authorization: str | None = Header(default=None)):
    _auth(authorization)
    data = _ollama("POST", "/api/show", json={"name": model}).json()
    info = data.get("model_info", {})
    keys = [str(k).lower() for k in info]
    context = next((v for k, v in info.items() if str(k).endswith(".context_length")), None)
    caps = data.get("capabilities", [])
    return {
        "mtp_supported": any(("mtp" in k or "draft" in k) for k in keys),
        "native_context": context, "capabilities": caps,
        "vision": "vision" in caps, "tools": "tools" in caps, "thinking": "thinking" in caps,
        "format": data.get("details", {}).get("format"),
        "family": data.get("details", {}).get("family"),
        "parameter_size": data.get("details", {}).get("parameter_size"),
        "quantization_level": data.get("details", {}).get("quantization_level"),
        "template": data.get("template", ""),
        "parameters": data.get("parameters", ""),
    }


@app.get("/api/server")
def server_info(authorization: str | None = Header(default=None)):
    _auth(authorization)
    try:
        version = _ollama("GET", "/api/version", timeout=5).json().get("version")
    except HTTPException:
        version = None
    return {
        "version": version,
        "kv_cache_type": os.environ.get("OLLAMA_KV_CACHE_TYPE", "runtime default / not exposed"),
        "num_parallel": os.environ.get("OLLAMA_NUM_PARALLEL", "runtime default / not exposed"),
        "gpu_selection": "Managed by Ollama runtime; per-GPU pinning is not exposed by the standard API",
        "mcp": "No MCP server manager is configured in this dashboard backend",
    }


@app.get("/api/usage")
def usage(period: str = "all", session_id: str | None = None, authorization: str | None = Header(default=None)):
    _auth(authorization)
    now = time.time()
    since = 0 if period == "all" else now - (7 if period == "7d" else 30) * 86400
    with _db() as conn:
        query = "SELECT * FROM requests WHERE created_at >= ?"
        params: list[Any] = [since]
        if session_id:
            query += " AND session_id = ?"
            params.append(session_id)
        rows = [dict(r) for r in conn.execute(query + " ORDER BY created_at DESC", params).fetchall()]
    models_summary: dict[str, dict[str, int]] = {}
    days: dict[str, dict[str, int]] = {}
    hours: dict[int, int] = {}
    for row in rows:
        model = row["model"]
        agg = models_summary.setdefault(model, {"input": 0, "output": 0, "requests": 0})
        agg["input"] += row["prompt_tokens"]; agg["output"] += row["output_tokens"]; agg["requests"] += 1
        day = time.strftime("%Y-%m-%d", time.localtime(row["created_at"]))
        days.setdefault(day, {"messages": 0, "tokens": 0})["messages"] += 1
        days[day]["tokens"] += row["prompt_tokens"] + row["output_tokens"]
        hour = time.localtime(row["created_at"]).tm_hour
        hours[hour] = hours.get(hour, 0) + 1
    favorite = max(models_summary, key=lambda k: models_summary[k]["input"] + models_summary[k]["output"]) if models_summary else None
    return {
        "requests": rows, "sessions": len({r["session_id"] for r in rows}),
        "messages": len(rows), "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "active_days": len(days), "peak_hour": max(hours, key=hours.get) if hours else None,
        "favorite_model": favorite, "models": models_summary, "days": days,
    }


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
def load_model(body: LoadRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    _ollama("POST", "/api/generate", json={"model": body.model, "prompt": "", "stream": False, "keep_alive": body.keep_alive}, timeout=900)
    return {"loaded": body.model, "keep_alive": body.keep_alive}


@app.post("/api/models/unload")
def unload_model(body: ModelRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    _ollama("POST", "/api/generate", json={"model": body.model, "prompt": "", "stream": False, "keep_alive": 0}, timeout=120)
    return {"unloaded": body.model}


@app.post("/api/chat")
def chat(body: ChatRequest, authorization: str | None = Header(default=None)):
    _auth(authorization)
    allowed = {
        "num_ctx", "temperature", "top_p", "top_k", "min_p", "repeat_penalty",
        "presence_penalty", "frequency_penalty", "seed", "num_batch", "num_gpu",
        "num_thread", "num_predict", "draft_num_predict", "mirostat", "mirostat_tau", "mirostat_eta",
        "penalize_newline", "stop",
    }
    options = {k: v for k, v in body.options.items() if k in allowed}
    started = time.time()
    def stream():
        final: dict[str, Any] = {}
        try:
            with requests.post(OLLAMA + "/api/chat",
                json={"model": body.model, "messages": body.messages, "stream": True, "options": options},
                stream=True, timeout=(15, 3600)) as response:
                response.raise_for_status()
                for line in response.iter_lines():
                    if line:
                        try:
                            chunk = json.loads(line)
                            if chunk.get("done"):
                                final = chunk
                        except json.JSONDecodeError:
                            pass
                        yield line + b"\n"
            duration = max(0.001, time.time() - started)
            prompt_tokens = int(final.get("prompt_eval_count") or 0)
            output_tokens = int(final.get("eval_count") or 0)
            prompt_tps = prompt_tokens / (final.get("prompt_eval_duration", 0) / 1e9) if final.get("prompt_eval_duration") else None
            generation_tps = output_tokens / (final.get("eval_duration", 0) / 1e9) if final.get("eval_duration") else None
            _record_usage(body.session_id, body.model, started, prompt_tokens, output_tokens, prompt_tps, generation_tps, duration)
        except Exception as exc:
            yield (json.dumps({"error": str(exc)}) + "\n").encode()
    return StreamingResponse(stream(), media_type="application/x-ndjson")
