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
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

OLLAMA = os.environ.get("DASHBOARD_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
API_KEY_FILE = Path("/tmp/ollama_api_key")
DEFAULT_MODEL = os.environ.get("DASHBOARD_MODEL", "qwen4:35b-a3b-q4_K_M")
JOBS: dict[str, dict[str, Any]] = {}
app = FastAPI(title="DevZoneX AI Control Center", docs_url=None, redoc_url=None)

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>DevZoneX Control Center</title>
<style>
:root{color-scheme:dark;--bg:#090d12;--panel:#111923;--panel2:#17222e;--line:#263444;--text:#edf4fa;--muted:#8fa1b3;--green:#72e0a1;--blue:#72b7ff;--red:#ff7d85}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 70% -20%,#173047 0,transparent 40%),var(--bg);color:var(--text);font:14px system-ui,Segoe UI,sans-serif}
header{display:flex;align-items:center;justify-content:space-between;padding:18px 22px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#0b1119ed;backdrop-filter:blur(12px);z-index:3}
.brand{font-weight:750;font-size:18px}.brand span{color:var(--green)}.muted{color:var(--muted)}.wrap{max-width:1400px;margin:auto;padding:20px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px}.panel{background:linear-gradient(145deg,var(--panel),#0e151e);border:1px solid var(--line);border-radius:15px;padding:16px;min-width:0}
.panel h3{margin:0 0 14px;font-size:14px}.metric{font-size:25px;font-weight:750;margin:5px 0}.sub{font-size:12px;color:var(--muted)}
.bar{height:7px;background:#263443;border-radius:9px;overflow:hidden;margin:10px 0}.bar i{display:block;height:100%;background:linear-gradient(90deg,#48b9e8,var(--green));width:0}
.layout{display:grid;grid-template-columns:1.1fr 1fr;gap:14px;margin-top:14px}.wide{grid-column:1/-1}
button,input,select,textarea{font:inherit;color:var(--text);background:#0c141d;border:1px solid var(--line);border-radius:9px;padding:10px}
button{cursor:pointer;background:#1c3340;border-color:#31576a}button.primary{background:#1c684b;border-color:#348b66}button.danger{background:#4a252c;border-color:#75404a}button:disabled{opacity:.4;cursor:not-allowed}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.row>*{flex:1}.row button{flex:0 0 auto}.stack{display:grid;gap:9px}
label{display:grid;gap:5px;color:var(--muted);font-size:12px}input,select,textarea{width:100%}
.gpu{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.gpu-card{padding:12px;border-radius:11px;background:var(--panel2);border:1px solid var(--line)}
.tabs{display:flex;gap:7px;overflow:auto;margin:14px 0}.tabs button{white-space:nowrap}.tabs button.active{background:#225d48;border-color:#398d6c}
#chatlog{height:330px;overflow:auto;background:#0b121a;border:1px solid var(--line);border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:10px}
.msg{padding:10px 12px;border-radius:12px;max-width:90%;white-space:pre-wrap;overflow-wrap:anywhere}.user{align-self:flex-end;background:#1c3d50}.assistant{align-self:flex-start;background:#18252f}
.hidden{display:none!important}.status{color:var(--green)}.error{color:var(--red)}.pill{border:1px solid var(--line);border-radius:20px;padding:5px 9px;color:var(--muted);font-size:12px}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:9px;border-bottom:1px solid var(--line);font-size:13px}
@media(max-width:850px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.layout{grid-template-columns:1fr}.wrap{padding:12px}header{padding:14px}.gpu{grid-template-columns:1fr 1fr}}
@media(max-width:480px){.grid{grid-template-columns:1fr 1fr}.metric{font-size:21px}.gpu{grid-template-columns:1fr}.panel{padding:12px}}
</style></head><body>
<header><div class="brand">DevZoneX <span>AI Control Center</span></div><div class="row" style="flex:0 1 auto"><span id="live" class="pill">Connecting…</span><button onclick="logout()">Lock</button></div></header>
<div class="wrap">
<section id="login" class="panel" style="max-width:440px;margin:50px auto"><h2>Unlock Control Center</h2><p class="muted">Enter the private dashboard API key. It stays in this browser session.</p><label>API key<input id="key" type="password" autocomplete="current-password"></label><button class="primary" style="width:100%;margin-top:12px" onclick="login()">Unlock</button><p id="loginerr" class="error"></p></section>
<main id="main" class="hidden">
<div class="grid">
<div class="panel"><div class="sub">CPU usage</div><div class="metric" id="cpu">—</div><div class="bar"><i id="cpubar"></i></div><div class="sub" id="cpudetail">Waiting for telemetry</div></div>
<div class="panel"><div class="sub">System memory</div><div class="metric" id="ram">—</div><div class="bar"><i id="rambar"></i></div><div class="sub" id="ramdetail">—</div></div>
<div class="panel"><div class="sub">Disk usage</div><div class="metric" id="disk">—</div><div class="bar"><i id="diskbar"></i></div><div class="sub" id="diskdetail">—</div></div>
<div class="panel"><div class="sub">Model / runtime</div><div class="metric" id="modelstate">—</div><div class="sub" id="runtime">Ollama local API</div></div>
</div>
<div class="layout">
<section class="panel wide"><h3>Dual GPU telemetry</h3><div class="gpu" id="gpus"><div class="muted">Waiting for nvidia-smi…</div></div></section>
<section class="panel"><h3>Model manager</h3><div class="stack"><label>Installed models<select id="models"></select></label><div class="row"><button onclick="refreshModels()">Refresh</button><button onclick="loadModel()">Load</button><button onclick="unloadModel()">Unload</button></div><label>Pull model tag<input id="pulltag" placeholder="publisher/model:tag"></label><button class="primary" onclick="pullModel()">Pull model</button><button class="danger" onclick="deleteModel()">Delete selected model</button><div id="job" class="sub"></div></div></section>
<section class="panel"><h3>Inference settings</h3><div class="stack">
<label>Context length<select id="ctx"><option value="65536">64K</option><option value="131072">128K</option><option value="262144" selected>256K</option><option value="524288">512K</option><option value="1048576">1M (if supported)</option></select></label>
<div class="row"><label>Temperature<input id="temp" type="number" min="0" max="2" step=".05" value=".7"></label><label>Top-P<input id="topp" type="number" min="0" max="1" step=".05" value=".8"></label><label>Top-K<input id="topk" type="number" min="1" max="200" value="20"></label></div>
<div class="sub">GPU placement is managed by the existing Ollama runtime. KV-cache and MTP controls are shown only when model/backend support is detected.</div><div id="mtp" class="pill">MTP: checking model metadata…</div>
<button onclick="applySettings()">Apply to next chat</button><div id="settingsmsg" class="sub"></div></div></section>
<section class="panel wide"><h3>AI chat <span class="pill" id="chatmodel">Qwen4</span></h3><div id="chatlog"></div><div class="row" style="margin-top:10px"><textarea id="prompt" rows="2" placeholder="Message the model…"></textarea><button class="primary" onclick="sendChat()">Send</button></div><div class="row sub"><span id="tok">Tokens/s: —</span><span id="usage">Context usage: —</span><button onclick="clearChat()">Clear history</button></div></section>
</div>
</main></div>
<script>
let token=sessionStorage.getItem("cc-key")||"", selectedModel="", settings={num_ctx:262144,temperature:.7,top_p:.8,top_k:20}, history=[];
const $=id=>document.getElementById(id);
const API_PREFIX=window.location.pathname.startsWith("/dashboard")?"/dashboard":"";async function api(path,opts={}){opts.headers={...(opts.headers||{}),Authorization:"Bearer "+token};let r=await fetch(API_PREFIX+path,opts);if(r.status===401)logout();if(!r.ok)throw new Error((await r.text()).slice(0,300));return r}
function login(){token=$("key").value.trim();api("/api/status").then(()=>{sessionStorage.setItem("cc-key",token);$("login").classList.add("hidden");$("main").classList.remove("hidden");init()}).catch(e=>$("loginerr").textContent="Authentication failed: "+e.message)}
function logout(){token="";sessionStorage.removeItem("cc-key");$("main").classList.add("hidden");$("login").classList.remove("hidden")}
function pct(v){return Math.max(0,Math.min(100,Number(v)||0))}
function metric(id,bar,v,detail){$(id).textContent=(v??"—");$(bar).style.width=pct(parseFloat(v))*1+"%";$(detail).textContent=detail}
async function refresh(){try{let d=await (await api("/api/status")).json();$("live").textContent="Live · "+new Date().toLocaleTimeString();$("cpu").textContent=d.cpu.percent+"%";$("cpubar").style.width=d.cpu.percent+"%";$("cpudetail").textContent=d.cpu.count+" logical cores";$("ram").textContent=d.memory.percent+"%";$("rambar").style.width=d.memory.percent+"%";$("ramdetail").textContent=d.memory.used_gb+" / "+d.memory.total_gb+" GB";$("disk").textContent=d.disk.percent+"%";$("diskbar").style.width=d.disk.percent+"%";$("diskdetail").textContent=d.disk.used_gb+" / "+d.disk.total_gb+" GB";$("modelstate").textContent=d.ollama.ok?"Online":"Offline";$("runtime").textContent=d.ollama.model||"Ollama API ready";$("gpus").innerHTML=d.gpus.length?d.gpus.map(g=>'<div class="gpu-card"><b>GPU '+g.index+' · '+g.name+'</b><div class="metric">'+g.utilization+'%</div><div class="sub">Utilization · '+g.temperature+'°C</div><div class="bar"><i style="width:'+pct(g.memory_percent)+'%"></i></div><div class="sub">VRAM '+g.memory_used+' / '+g.memory_total+' MiB ('+g.memory_percent+'%)</div></div>').join(""):'<div class="muted">No NVIDIA GPU telemetry available</div>'}catch(e){$("live").textContent="Disconnected"}}
async function refreshModels(){try{let d=await(await api("/api/models")).json();let sel=$("models");let old=sel.value;sel.innerHTML=d.models.map(m=>'<option value="'+m.name+'">'+m.name+' · '+(m.size_gb||"?")+' GB</option>').join("");if(old)sel.value=old;selectedModel=sel.value||"";$("chatmodel").textContent=selectedModel||"No model";let meta=await(await api("/api/capabilities?model="+encodeURIComponent(selectedModel))).json();$("mtp").textContent=meta.mtp_supported?"MTP metadata detected; backend-specific controls are not assumed":"MTP not detected; controls disabled";$("mtp").className="pill";for(let opt of $("ctx").options){opt.disabled=!!(meta.native_context&&Number(opt.value)>Number(meta.native_context))}if(meta.native_context){$("ctx").title="Native context: "+meta.native_context+" tokens"}}catch(e){$("job").textContent=e.message}}
async function action(path,data){return(await api(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data||{})})).json()}
async function loadModel(){try{await action("/api/models/load",{model:$("models").value});$("job").textContent="Load request sent";refresh()}catch(e){$("job").textContent=e.message}}
async function unloadModel(){try{await action("/api/models/unload",{model:$("models").value});$("job").textContent="Unload request sent"}catch(e){$("job").textContent=e.message}}
async function pullModel(){let tag=$("pulltag").value.trim();if(!tag)return;try{let d=await action("/api/models/pull",{model:tag});$("job").textContent="Pull started: "+d.job;watchJob(d.job)}catch(e){$("job").textContent=e.message}}
async function watchJob(id){let t=setInterval(async()=>{try{let d=await(await api("/api/jobs/"+id)).json();$("job").textContent=d.status+" · "+(d.progress||"");if(["done","error"].includes(d.status)){clearInterval(t);refreshModels()}}catch(e){clearInterval(t)}},2000)}
async function deleteModel(){let m=$("models").value;if(!m||!confirm("Permanently delete model "+m+" from this Ollama store?"))return;try{await action("/api/models/delete",{model:m});$("job").textContent="Model deleted";refreshModels()}catch(e){$("job").textContent=e.message}}
function applySettings(){settings={num_ctx:Number($("ctx").value),temperature:Number($("temp").value),top_p:Number($("topp").value),top_k:Number($("topk").value)};$("settingsmsg").textContent="Settings will apply to the next chat request."}
function addMsg(role,text){let el=document.createElement("div");el.className="msg "+role;el.textContent=text;$("chatlog").appendChild(el);$("chatlog").scrollTop=$("chatlog").scrollHeight;return el}
async function sendChat(){let text=$("prompt").value.trim();if(!text)return;let model=$("models").value;if(!model){$("job").textContent="Pull or select a model first";return}$("prompt").value="";history.push({role:"user",content:text});addMsg("user",text);let bubble=addMsg("assistant","");let started=performance.now();try{let r=await api("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model,messages:history,options:settings})});let reader=r.body.getReader(),decoder=new TextDecoder(),buf="",answer="",last={};while(true){let x=await reader.read();if(x.done)break;buf+=decoder.decode(x.value,{stream:true});let lines=buf.split("\n");buf=lines.pop();for(let line of lines){if(!line.trim())continue;let p=JSON.parse(line);if(p.message?.content){answer+=p.message.content;bubble.textContent=answer;$("chatlog").scrollTop=$("chatlog").scrollHeight}if(p.done)last=p}}history.push({role:"assistant",content:answer});let elapsed=(performance.now()-started)/1000;let tps=last.eval_count&&last.eval_duration?last.eval_count/(last.eval_duration/1e9):0;$("tok").textContent="Tokens/s: "+(tps?tps.toFixed(1):"—");let used=Number(last.prompt_eval_count||0),limit=Number(settings.num_ctx||262144),ratio=used?Math.min(100,used*100/limit).toFixed(1):"—";$("usage").textContent="Context usage: "+ratio+"% · "+used+" / "+limit+" prompt tokens · "+(last.eval_count||0)+" output tokens"}catch(e){bubble.textContent="Request failed: "+e.message}}
function clearChat(){history=[];$("chatlog").innerHTML="";$("tok").textContent="Tokens/s: —";$("usage").textContent="Context usage: —"}
async function init(){await refreshModels();await refresh();setInterval(refresh,4000)}
if(token){$("key").value=token;login()}
</script></body></html>"""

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
    command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.run(command, capture_output=True, text=True, timeout=8, check=True).stdout
        rows = []
        for line in output.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) < 6:
                continue
            total, used = int(float(p[2])), int(float(p[3]))
            rows.append({"index": int(p[0]), "name": p[1], "memory_total": total, "memory_used": used,
                         "memory_percent": round(used * 100 / max(total, 1), 1),
                         "utilization": int(float(p[4])), "temperature": int(float(p[5]))})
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

@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(PAGE)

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

