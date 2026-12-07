import React, { useCallback, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API = "";
const initialSettings = { num_ctx: 262144, temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0, repeat_penalty: 1.1, presence_penalty: 0, frequency_penalty: 0, seed: 0, num_batch: 512, num_gpu: -1, num_thread: 0, num_predict: -1, draft_num_predict: 0 };
const fmt = (v, digits = 1) => v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits });
const gb = mib => mib == null ? "—" : (Number(mib) / 1024).toFixed(1);
const pct = v => Math.max(0, Math.min(100, Number(v) || 0));

function App() {
  const [token, setToken] = useState(sessionStorage.getItem("ionex-key") || "");
  const [keyInput, setKeyInput] = useState("");
  const [unlocked, setUnlocked] = useState(false);
  const [page, setPage] = useState("Monitor");
  const [status, setStatus] = useState(null);
  const [runtime, setRuntime] = useState({ instances: [] });
  const [serverInfo, setServerInfo] = useState({});
  const [usageReport, setUsageReport] = useState(null);
  const [usagePeriod, setUsagePeriod] = useState("all");
  const [sessionId] = useState(() => { const old = sessionStorage.getItem("ionex-session"); if (old) return old; const id = crypto.randomUUID(); sessionStorage.setItem("ionex-session", id); return id; });
  const [imageData, setImageData] = useState(null);
  const [configText, setConfigText] = useState(JSON.stringify(initialSettings, null, 2));
  const [keepAlive, setKeepAlive] = useState("30m");
  const [models, setModels] = useState([]);
  const [selected, setSelected] = useState("");
  const [capability, setCapability] = useState({});
  const [settings, setSettings] = useState(initialSettings);
  const [settingsNote, setSettingsNote] = useState("");
  const [prompt, setPrompt] = useState("");
  const [messages, setMessages] = useState([]);
  const [requests, setRequests] = useState([]);
  const [sending, setSending] = useState(false);
  const [job, setJob] = useState("");
  const [live, setLive] = useState("Connecting");
  const [samples, setSamples] = useState([]);
  const [lastRate, setLastRate] = useState(null);
  const [lastPromptRate, setLastPromptRate] = useState(null);
  const [lastContext, setLastContext] = useState(null);
  const [usage, setUsage] = useState({ sessions: 1, messages: 0, promptTokens: 0, outputTokens: 0, activeDays: 1 });
  const [error, setError] = useState("");

  const api = useCallback(async (path, options = {}) => {
    const headers = { ...(options.headers || {}), Authorization: "Bearer " + token };
    const response = await fetch(API + path, { ...options, headers });
    if (response.status === 401) throw new Error("Session expired. Unlock the dashboard again.");
    if (!response.ok) throw new Error((await response.text()).slice(0, 280));
    return response;
  }, [token]);

  const refreshRuntime = useCallback(async () => { const data = await (await api("/api/runtime")).json(); setRuntime(data); }, [api]);
  const refreshUsage = useCallback(async (period = usagePeriod) => { const data = await (await api("/api/usage?period=" + period)).json(); setUsageReport(data); }, [api, usagePeriod, sessionId]);
  const refreshModels = useCallback(async () => {
    const data = await (await api("/api/models")).json();
    setModels(data.models || []);
    setSelected(old => (data.models || []).some(m => m.name === old) ? old : data.models?.[0]?.name || "");
  }, [api]);

  const refresh = useCallback(async () => {
    try {
      const data = await (await api("/api/status")).json();
      setStatus(data);
      setLive("Live · " + new Date().toLocaleTimeString());
      setSamples(old => [...old, { at: Date.now(), gpu: (data.gpus || []).map(g => g.utilization), ram: data.memory?.percent, read: data.disk?.read_bytes, write: data.disk?.write_bytes, generation: lastRate, prompt: lastPromptRate }].slice(-90));
    } catch (e) {
      setLive("Disconnected");
      setError(e.message);
    }
  }, [api, lastRate, lastPromptRate]);

  const unlock = async value => {
    const candidate = value.trim();
    if (!candidate) return;
    try {
      const response = await fetch("/api/status", { headers: { Authorization: "Bearer " + candidate } });
      if (!response.ok) throw new Error("Authentication failed. Check the private API key.");
      sessionStorage.setItem("ionex-key", candidate);
      setToken(candidate);
      setStatus(await response.json());
      setUnlocked(true);
      setLive("Live");
      setError("");
    } catch (e) { setError(e.message); }
  };

  const lock = () => {
    sessionStorage.removeItem("ionex-key");
    setToken("");
    setUnlocked(false);
    setMessages([]);
    setRequests([]);
  };

  useEffect(() => {
    if (!token || unlocked) return;
    let active = true;
    fetch("/api/status", { headers: { Authorization: "Bearer " + token } })
      .then(async r => { if (!r.ok) throw new Error("Unlock required"); return r.json(); })
      .then(data => { if (active) { setStatus(data); setUnlocked(true); setLive("Live"); } })
      .catch(() => { sessionStorage.removeItem("ionex-key"); setToken(""); });
    return () => { active = false; };
  }, [token, unlocked]);

  useEffect(() => {
    if (!unlocked) return;
    refresh();
    refreshModels().catch(e => setError(e.message));
    refreshRuntime().catch(e => setError(e.message));
    api("/api/server").then(r => r.json()).then(setServerInfo).catch(() => {});
    refreshUsage("all").catch(() => {});
    const timer = setInterval(() => { refresh(); refreshRuntime().catch(() => {}); }, 4000);
    return () => clearInterval(timer);
  }, [unlocked, refresh, refreshModels, refreshRuntime, refreshUsage, api]);

  useEffect(() => {
    if (!selected || !unlocked) return;
    api("/api/capabilities?model=" + encodeURIComponent(selected))
      .then(r => r.json()).then(setCapability).catch(() => setCapability({}));
  }, [selected, unlocked, api]);

  const post = async (path, body) => (await api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })).json();

  const runAction = async (label, path, body) => {
    setJob(label + "…");
    setError("");
    try {
      const result = await post(path, body);
      setJob(label + " completed");
      if (path.includes("/pull")) watchJob(result.job);
      await refreshModels();
    } catch (e) { setJob(label + " failed"); setError(e.message); }
  };

  const watchJob = async id => {
    for (let i = 0; i < 720; i++) {
      await new Promise(resolve => setTimeout(resolve, 2000));
      try {
        const d = await (await api("/api/jobs/" + id)).json();
        setJob(d.status + (d.progress ? " · " + d.progress : ""));
        if (d.status === "done" || d.status === "error") { await refreshModels(); return; }
      } catch (e) { setError(e.message); return; }
    }
  };

  const send = async () => {
    const text = prompt.trim();
    if (!text || !selected || sending) return;
    const userMessage = { role: "user", content: text, ...(imageData ? { images: [imageData.base64], imagePreview: imageData.dataUrl } : {}) };
    const next = [...messages, userMessage];
    setMessages([...next, { role: "assistant", content: "" }]);
    setPrompt("");
    setImageData("");
    setSending(true);
    const started = performance.now();
    let answer = "", final = {};
    try {
      const response = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: selected, messages: next.map(({ imagePreview, ...message }) => message), options: settings, session_id: sessionId }) });
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const part = await reader.read();
        if (part.done) break;
        buffer += decoder.decode(part.value, { stream: true });
        const lines = buffer.split("\n"); buffer = lines.pop();
        for (const line of lines) {
          if (!line.trim()) continue;
          const chunk = JSON.parse(line);
          if (chunk.error) throw new Error(chunk.error);
          if (chunk.message?.content) {
            answer += chunk.message.content;
            setMessages([...next, { role: "assistant", content: answer }]);
          }
          if (chunk.done) final = chunk;
        }
      }
      const seconds = Math.max(0.001, (performance.now() - started) / 1000);
      const tps = final.eval_count && final.eval_duration ? final.eval_count / (final.eval_duration / 1e9) : null;
      const promptTokens = Number(final.prompt_eval_count || 0);
      const promptRate = final.prompt_eval_count && final.prompt_eval_duration ? final.prompt_eval_count / (final.prompt_eval_duration / 1e9) : null;
      setLastPromptRate(promptRate);
      setLastContext({ used: promptTokens, max: Number(settings.num_ctx || 262144) });
      const outputTokens = Number(final.eval_count || 0);
      setLastRate(tps);
      setUsage(old => ({ ...old, messages: old.messages + 1, promptTokens: old.promptTokens + promptTokens, outputTokens: old.outputTokens + outputTokens }));
      setRequests(old => [{ time: Date.now(), model: selected, promptTokens, outputTokens, tps, promptTps: promptRate, duration: seconds }, ...old].slice(0, 50));
      setSamples(old => [...old, { at: Date.now(), gpu: status?.gpus?.map(g => g.utilization) || [], generation: tps, prompt: promptRate, read: status?.disk?.read_bytes, write: status?.disk?.write_bytes }].slice(-90));
      refreshUsage(usagePeriod).catch(() => {});
    } catch (e) {
      answer = "Request failed: " + e.message;
      setMessages([...next, { role: "assistant", content: answer }]);
    } finally { setSending(false); }
  };

  const gpuTotal = (status?.gpus || []).reduce((n, g) => n + Number(g.memory_total || 0), 0);
  const gpuUsed = (status?.gpus || []).reduce((n, g) => n + Number(g.memory_used || 0), 0);
  const avgGpu = status?.gpus?.length ? status.gpus.reduce((n, g) => n + Number(g.utilization || 0), 0) / status.gpus.length : null;
  const currentModel = models.find(m => m.name === selected);
  const diskRate = samples.length > 1 ? (() => { const a = samples[samples.length-2], b = samples[samples.length-1], seconds = Math.max(.001,(b.at-a.at)/1000); return { read: a.read == null || b.read == null ? null : Math.max(0,(b.read-a.read)/seconds/1024**2), write: a.write == null || b.write == null ? null : Math.max(0,(b.write-a.write)/seconds/1024**2) }; })() : {read:null,write:null};
  const nav = ["Monitor", "Models", "Configuration", "AI Chat", "Usage"];
  const pageDescriptions = { Monitor: "Live hardware telemetry and inference performance", Models: "Manage models installed in your Ollama runtime", Configuration: "Tune inference behaviour and inspect runtime capabilities", "AI Chat": "Chat directly with your selected Ollama model", Usage: "Review token consumption and request history" };
  const updateSetting = (key, value) => setSettings(old => ({ ...old, [key]: Number(value) }));
  useEffect(() => setConfigText(JSON.stringify(settings, null, 2)), [settings]);
  const applyJsonSettings = () => { try { const parsed = JSON.parse(configText); const allowed = Object.keys(initialSettings); if (!parsed || Array.isArray(parsed) || typeof parsed !== "object" || Object.keys(parsed).some(k => !allowed.includes(k))) throw new Error("Only supported Ollama inference options are allowed."); setSettings({ ...initialSettings, ...parsed }); setSettingsNote("Validated settings applied to subsequent chat requests."); } catch (e) { setSettingsNote("Invalid settings JSON: " + e.message); } };

  if (!unlocked) return <div className="unlock"><div className="unlock-card"><div className="brand-mark">I</div><p className="eyebrow">IONEX · PRIVATE INSTANCE</p><h1>AI Control Center</h1><p className="muted">Unlock your private Kaggle dashboard.</p><form onSubmit={e => { e.preventDefault(); unlock(keyInput); }}><label>Private API key</label><input type="password" autoComplete="current-password" value={keyInput} onChange={e => setKeyInput(e.target.value)} placeholder="Enter dashboard key" /><button className="primary">Unlock Control Center</button></form>{error && <p className="error">{error}</p>}<p className="tiny">Your key stays in this browser session.</p></div></div>;

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">I</div><div><strong>IONEX</strong><span>AI CONTROL CENTER</span></div></div>
      <div className="side-label">WORKSPACE</div>
      {nav.map((item, i) => <button key={item} className={"nav-item " + (page === item ? "active" : "")} aria-current={page === item ? "page" : undefined} onClick={() => setPage(item)}><span className="nav-icon">{["◫", "▦", "⚙", "⌁", "▤"][i]}</span>{item}</button>)}
      <div className="sidebar-bottom"><span className="live-dot" /> Ollama runtime <small>{status?.ollama?.ok ? "Connected" : "Offline"}</small><button onClick={lock}>Lock dashboard</button></div>
    </aside>
    <main className="main">
      <header className="topbar"><div className="topbar-copy"><span className="eyebrow">IONEX WORKSPACE / {page.toUpperCase()}</span><h1>{page}</h1><p>{pageDescriptions[page]}</p></div><div className="top-actions">{selected && <span className="topbar-model" title={selected}>MODEL · {selected}</span>}<span className="status-pill"><i />{live}</span><button className="icon-button" aria-label="Refresh dashboard data" title="Refresh" onClick={() => { refresh(); refreshModels(); refreshRuntime(); refreshUsage(); }}>↻</button></div></header>
      {error && <div className="notice error">{error}<button onClick={() => setError("")}>Dismiss</button></div>}
      {page === "Monitor" && <div className="content">
        <div className="metric-grid">
          <Metric label="GPU LOAD" value={avgGpu == null ? "—" : fmt(avgGpu, 0) + "%"} note={(status?.gpus || []).length + " visible devices"} />
          <Metric label="VRAM IN USE" value={fmt(gpuUsed / 1024, 1) + " / " + fmt(gpuTotal / 1024, 1) + " GB"} note="Combined device memory" />
          <Metric label="GENERATION SPEED" value={lastRate == null ? "—" : fmt(lastRate) + " tok/s"} note="Most recent completed response" />
          <Metric label="PROMPT PROCESSING" value={lastPromptRate == null ? "—" : fmt(lastPromptRate) + " tok/s"} note="Most recent prompt evaluation" />
          <Metric label="CONTEXT USED" value={lastContext ? fmt(lastContext.used / lastContext.max * 100) + "%" : "—"} note={lastContext ? fmt(lastContext.used,0) + " / " + fmt(lastContext.max,0) + " tokens" : "No chat request yet"} />
          <Metric label="ACTIVE MODEL" value={currentModel?.name || status?.ollama?.model || "No model"} note={currentModel ? fmt(currentModel.size_gb) + " GB on disk" : "Ollama runtime"} />
        </div>
        <div className="section-heading"><div><h2>Hardware & performance</h2><p>Live readings from the Kaggle host and Ollama.</p></div><span className="tag">REFRESH · 4 SEC</span><button onClick={() => window.print()}>Export / print</button></div>
        <div className="gpu-grid">{(status?.gpus || []).map(g => <section className="card gpu-card" key={g.index}><div className="card-head"><div><span className="eyebrow">DEVICE {g.index}</span><h3>{g.name}</h3></div><span className="tag">GPU {g.index + 1}</span></div><div className="gpu-primary"><strong>{fmt(g.utilization, 0)}%</strong><span>GPU utilization</span></div><Meter label="VRAM" value={g.memory_used} max={g.memory_total} suffix="MiB" /><div className="gpu-foot"><span>{fmt(g.temperature, 0)} °C <small>Temperature</small></span><span>{fmt(g.power_w)} W <small>Power draw</small></span><span>{fmt(g.memory_used, 0)} / {fmt(g.memory_total, 0)} <small>MiB VRAM</small></span></div></section>)}</div>
        <div className="two-col"><section className="card"><div className="card-head"><div><h3>GPU performance history</h3><p>GPU utilization samples from this session</p></div></div><Spark samples={samples} /><div className="legend"><span>GPU 0 / GPU 1 utilization</span><span>{samples.length} samples</span></div></section><section className="card"><div className="card-head"><div><h3>Host resources</h3><p>CPU, system memory and disk</p></div></div><Meter label="CPU load" value={status?.cpu?.percent} max={100} suffix="%" /><Meter label="System RAM" value={status?.memory?.used_gb} max={status?.memory?.total_gb} suffix="GB" /><Meter label="Disk usage" value={status?.disk?.used_gb} max={status?.disk?.total_gb} suffix="GB" /><div className="capability"><span>Disk read speed</span><strong>{diskRate.read == null ? "Collecting…" : fmt(diskRate.read) + " MB/s"}</strong></div><div className="capability"><span>Disk write speed</span><strong>{diskRate.write == null ? "Collecting…" : fmt(diskRate.write) + " MB/s"}</strong></div></section></div>
        <div className="two-col"><section className="card"><div className="card-head"><div><h3>Inference speed history</h3><p>Prompt processing and generated tokens per second</p></div></div><Spark samples={samples} metric="speed" /><div className="legend"><span>Generation / prompt tok/s</span></div></section><section className="card"><div className="card-head"><div><h3>Runtime telemetry coverage</h3><p>What the Ollama API reports to this dashboard</p></div></div><div className="capability"><span>Loaded model instances</span><strong>{runtime.instances.length}</strong></div><div className="capability"><span>Queued request count</span><strong>Not exposed by Ollama API</strong></div><div className="capability"><span>Per-expert cache / KV cache occupancy</span><strong>Not exposed by Ollama API</strong></div></section></div>
        <section className="card"><div className="card-head"><div><h3>Running model instances</h3><p>Ollama-reported loaded models and VRAM use</p></div><span className="tag">{runtime.instances.length} loaded</span></div>{runtime.instances.length ? runtime.instances.map((m,i) => <div className="capability" key={m.name || i}><span><strong>{m.name}</strong><small className="muted"> {m.details?.family || "Model"} · {fmt(m.context_length || 0,0)} context</small></span><strong>{fmt(m.vram_gb)} GB VRAM</strong><button onClick={() => setSelected(m.name)}>Use in chat</button><button onClick={() => runAction("Unload model", "/api/models/unload", {model:m.name})}>Unload</button></div>) : <p className="empty-line">No models are currently loaded.</p>}<p className="tiny">Ollama does not expose per-request queued/active counts through its standard API; queue state is not fabricated here.</p></section>
        <section className="card"><div className="card-head"><div><h3>Recent requests</h3><p>Requests sent from this browser session</p></div><span className="tag">{requests.length} / 20</span></div><RequestTable requests={requests} /></section>
      </div>}
      {page === "Models" && <div className="content two-col">
        <section className="card"><div className="card-head"><div><h3>Installed models</h3><p>Models available in the Ollama model store</p></div><button onClick={() => refreshModels()}>Refresh</button></div>
          <div className="model-list">{models.map(m => <button key={m.name} className={"model-row " + (selected === m.name ? "selected" : "")} onClick={() => setSelected(m.name)}><span className="model-glyph">AI</span><span><strong>{m.name}</strong><small>{fmt(m.size_gb)} GB · {m.details?.family || "Unknown family"} · {m.details?.parameter_size || "size n/a"} · {m.details?.quantization_level || "quant n/a"}</small></span><span className="chevron">›</span></button>)}</div>
          <div className="actions"><button className="primary" disabled={!selected} onClick={() => runAction("Load model", "/api/models/load", { model: selected })}>Load model</button><button disabled={!selected} onClick={() => runAction("Unload model", "/api/models/unload", { model: selected })}>Unload</button><button className="danger" disabled={!selected || !window.confirm} onClick={() => { if (window.confirm("Delete " + selected + " from the Ollama model store?")) runAction("Delete model", "/api/models/delete", { model: selected }); }}>Delete</button></div>
        </section>
        <section className="card"><div className="card-head"><div><h3>Download a model</h3><p>Pull an Ollama model tag</p></div></div><label>Model tag<input id="pull-tag" placeholder="model:tag" /></label><button className="primary full" onClick={() => { const el = document.getElementById("pull-tag"); if (el.value.trim()) runAction("Pull model", "/api/models/pull", { model: el.value.trim() }); }}>Start download</button><p className="job-status">{job || "No active model task"}</p><div className="divider" /><h3>Selected model</h3><p className="muted">{selected || "Choose an installed model"}</p><label>Keep model loaded<select value={keepAlive} onChange={e => setKeepAlive(e.target.value)}><option value="5m">5 minutes</option><option value="30m">30 minutes</option><option value="1h">1 hour</option><option value="-1">Until unloaded</option></select></label><button className="primary full" disabled={!selected} onClick={() => runAction("Load model", "/api/models/load", { model: selected, keep_alive: keepAlive })}>Load selected with this duration</button><p className="tiny">Model loading and GPU placement remain managed by Ollama. Per-GPU pinning and Strata-specific split/KV-cache controls are not exposed by Ollama’s standard API.</p></section>
        <section className="card"><div className="card-head"><div><h3>Loaded model instances</h3><p>Live runtime details from Ollama</p></div></div>{runtime.instances.length ? runtime.instances.map((m,i) => <div className="capability" key={m.name || i}><span><strong>{m.name}</strong><small className="muted">Context {fmt(m.context_length || 0,0)} · {fmt(m.size_gb)} GB model</small></span><strong>{fmt(m.vram_gb)} GB VRAM</strong><button onClick={() => setSelected(m.name)}>Use in chat</button><button onClick={() => runAction("Unload model", "/api/models/unload", {model:m.name})}>Unload</button></div>) : <p className="empty-line">No loaded models.</p>}</section>
      </div>}
      {page === "Configuration" && <div className="content two-col">
        <section className="card"><div className="card-head"><div><h3>Responses & Sampling</h3><p>Applied to subsequent chat requests</p></div></div><h4 className="settings-group-title">Responses</h4>
          <label>Context length<select value={settings.num_ctx} onChange={e => updateSetting("num_ctx", e.target.value)}>{[32768,65536,131072,262144,524288,1048576].map(n => <option key={n} value={n}>{n >= 1048576 ? "1M" : (n/1024)+"K"}</option>)}</select></label>
          <h4 className="settings-group-title">Sampling</h4><label>Temperature <b>{settings.temperature.toFixed(2)}</b><input type="range" min="0" max="2" step="0.05" value={settings.temperature} onChange={e => updateSetting("temperature", e.target.value)} /></label>
          <label>Top-P <b>{settings.top_p.toFixed(2)}</b><input type="range" min="0" max="1" step="0.05" value={settings.top_p} onChange={e => updateSetting("top_p", e.target.value)} /></label>
          <label>Top-K <b>{settings.top_k}</b><input type="number" min="1" max="200" value={settings.top_k} onChange={e => updateSetting("top_k", e.target.value)} /></label>
          <label>Min-P <b>{settings.min_p}</b><input type="number" min="0" max="1" step="0.01" value={settings.min_p} onChange={e => updateSetting("min_p", e.target.value)} /></label>
          <label>Repetition penalty <input type="number" min="0" max="3" step="0.05" value={settings.repeat_penalty} onChange={e => updateSetting("repeat_penalty", e.target.value)} /></label>
          <label>Presence penalty <input type="number" min="-2" max="2" step="0.05" value={settings.presence_penalty} onChange={e => updateSetting("presence_penalty", e.target.value)} /></label>
          <label>Frequency penalty <input type="number" min="-2" max="2" step="0.05" value={settings.frequency_penalty} onChange={e => updateSetting("frequency_penalty", e.target.value)} /></label>
          <label>Seed <input type="number" value={settings.seed} onChange={e => updateSetting("seed", e.target.value)} /></label>
          <label>Maximum output tokens <input type="number" min="-1" value={settings.num_predict} onChange={e => updateSetting("num_predict", e.target.value)} /></label>
          <h4 className="settings-group-title">GPU & memory</h4><label>Batch size <input type="number" min="1" value={settings.num_batch} onChange={e => updateSetting("num_batch", e.target.value)} /></label>
          <label>GPU layers (-1 = auto) <input type="number" min="-1" value={settings.num_gpu} onChange={e => updateSetting("num_gpu", e.target.value)} /></label>
          <label>CPU threads (0 = auto) <input type="number" min="0" value={settings.num_thread} onChange={e => updateSetting("num_thread", e.target.value)} /></label>
          <h4 className="settings-group-title">Serving</h4><label>Keep-alive default<select value={keepAlive} onChange={e => setKeepAlive(e.target.value)}><option value="5m">5 minutes</option><option value="30m">30 minutes</option><option value="1h">1 hour</option><option value="-1">Until unloaded</option></select></label><div className="capability"><span>Parallel request setting</span><strong>{serverInfo.num_parallel || "Runtime default"}</strong></div><div className="capability"><span>GPU assignment</span><strong>Ollama-managed</strong></div><div className="capability"><span>KV cache precision</span><strong>{serverInfo.kv_cache_type || "Runtime default"}</strong></div><button className="primary full" onClick={() => setSettingsNote("Validated settings apply to future chat requests. Restart-required server settings remain read-only.")}>Apply settings</button><p className="job-status">{settingsNote}</p>
        </section>
        <section className="card"><div className="card-head"><div><h3>Model capabilities</h3><p>Detected from Ollama model metadata</p></div></div><div className="capability"><span>Native context</span><strong>{capability.native_context ? fmt(capability.native_context,0) + " tokens" : "Not reported"}</strong></div><div className="capability"><span>Model family / format</span><strong>{capability.family || "Not reported"} / {capability.format || "Not reported"}</strong></div><div className="capability"><span>Parameter size / quantization</span><strong>{capability.parameter_size || "—"} / {capability.quantization_level || "—"}</strong></div><div className="capability"><span>MTP metadata</span><strong>{capability.mtp_supported ? "Detected" : "Not detected"}</strong></div>
          <h4 className="settings-group-title">Expert Settings</h4><label className="mtp-toggle-row"><span><strong>Multi-Token Prediction (MTP)</strong><small>Uses Ollama draft_num_predict. ON requests 4 draft tokens; OFF sets it to 0.</small></span><input aria-label="Enable MTP" type="checkbox" checked={Number(settings.draft_num_predict || 0) > 0} onChange={e => setSettings(old => ({ ...old, draft_num_predict: e.target.checked ? 4 : 0 }))} /></label><div className="capability"><span>MTP request setting</span><strong>{Number(settings.draft_num_predict || 0) > 0 ? "ON · " + settings.draft_num_predict + " draft tokens" : "OFF · 0 draft tokens"}</strong></div><p className="tiny">Ollama applies this option only when the installed runtime and model support speculative drafting. The standard API does not report draft acceptance, so ON means requested—not independently verified as active.</p><h4 className="settings-group-title">Image reading</h4><div className="capability"><span>Vision / image input</span><strong>{capability.vision ? "Supported" : "Not detected"}</strong></div><h4 className="settings-group-title">Tools</h4><div className="capability"><span>Tool calling</span><strong>{capability.tools ? "Supported by model" : "Not detected"}</strong></div><div className="capability"><span>Thinking</span><strong>{capability.thinking ? "Supported" : "Not detected"}</strong></div><div className="capability"><span>KV cache type</span><strong>{serverInfo.kv_cache_type || "Not reported"}</strong></div><div className="capability"><span>Ollama version</span><strong>{serverInfo.version || "Not reported"}</strong></div><h4 className="settings-group-title">Recovery</h4><div className="capability"><span>Ollama connection</span><strong>{status?.ollama?.ok ? "Connected" : "Unavailable"}</strong></div><button onClick={() => { refresh(); refreshRuntime(); }}>Reconnect / refresh runtime</button><p className="tiny">Per-GPU pinning, Strata engine flags, direct KV-cache editing and MCP server lifecycle require runtime services not exposed by the standard Ollama API.</p><label>Advanced Ollama options (JSON)<textarea rows="10" spellCheck={false} value={configText} onChange={e => setConfigText(e.target.value)} /></label><button onClick={applyJsonSettings}>Validate and apply JSON</button></section>
      </div>}
      {page === "AI Chat" && <div className="content"><section className="card chat-card"><div className="card-head"><div><h3>Ionex AI Chat</h3><p>{selected || "Select an installed model in Models"}</p></div><span className="tag">{sending ? "GENERATING" : "READY"}</span></div><div className="chat-messages">{messages.length ? messages.map((m,i) => <div key={i} className={"chat-message " + m.role}><span>{m.role === "user" ? "YOU" : "QWEN"}</span>{m.images?.length ? <img className="chat-image" src={m.imagePreview || ""} alt="User upload" /> : null}<p>{m.content || (sending ? "Generating…" : "")}</p></div>) : <div className="empty-state"><div className="model-glyph">AI</div><h3>Start a conversation</h3><p>Your prompts are sent to the selected local Ollama model.</p></div>}</div><form className="chat-compose" onSubmit={e => { e.preventDefault(); send(); }}><textarea value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="Message your model…" rows="2" disabled={sending || !selected} /><label className="attach-image">＋ Image<input type="file" accept="image/*" disabled={sending || !capability.vision} onChange={e => { const file = e.target.files?.[0]; if (file) { const reader = new FileReader(); reader.onload = () => setImageData({ base64: String(reader.result).split(",")[1] || "", dataUrl: String(reader.result) }); reader.readAsDataURL(file); } }} /></label>{imageData ? <span className="tiny">Image attached</span> : null}<button className="primary" disabled={sending || !selected || !prompt.trim()}>Send ↗</button></form><div className="chat-stats"><span>{lastRate == null ? "Tokens/sec —" : fmt(lastRate) + " tokens/sec"}</span><span>{lastPromptRate == null ? "Prompt tok/s —" : fmt(lastPromptRate) + " prompt tok/s"}</span><span>Prompt + output tokens: {fmt(usage.promptTokens + usage.outputTokens,0)}</span><button onClick={() => setMessages([])}>Clear chat</button></div></section></div>}
      {page === "Usage" && <div className="content">
        <div className="section-heading"><div><h2>Usage analytics</h2><p>Recorded by the dashboard API in its local SQLite database.</p></div><select value={usagePeriod} onChange={e => { setUsagePeriod(e.target.value); refreshUsage(e.target.value); }}><option value="all">All time</option><option value="30d">Last 30 days</option><option value="7d">Last 7 days</option></select></div>
        <div className="metric-grid"><Metric label="SESSIONS" value={fmt(usageReport?.sessions || 0,0)} note="Distinct browser sessions" /><Metric label="MESSAGES" value={fmt(usageReport?.messages || 0,0)} note="Completed requests" /><Metric label="TOTAL TOKENS" value={fmt((usageReport?.prompt_tokens || 0)+(usageReport?.output_tokens || 0),0)} note="Prompt + generated" /><Metric label="ACTIVE DAYS" value={fmt(usageReport?.active_days || 0,0)} note="Days with completed requests" /><Metric label="PEAK HOUR" value={usageReport?.peak_hour == null ? "—" : new Date(2026,0,1,usageReport.peak_hour).toLocaleTimeString([], {hour:"numeric"})} note="Local runtime hour" /><Metric label="FAVORITE MODEL" value={usageReport?.favorite_model || "—"} note="Highest token use" /></div>
        <div className="two-col"><section className="card"><div className="card-head"><div><h3>Daily activity heatmap</h3><p>Completed requests per day</p></div></div><div className="usage-heatmap">{Object.entries(usageReport?.days || {}).sort((a,b)=>a[0].localeCompare(b[0])).slice(-84).map(([day,d]) => <span key={day} title={day + ": " + d.messages + " requests"} data-level={Math.min(4,Math.ceil(d.messages/Math.max(1,...Object.values(usageReport?.days || {}).map(v=>v.messages))*4))} />)}</div><p className="tiny">History is retained in the Kaggle runtime's local SQLite database; it resets if that runtime storage is deleted.</p></section>
        <section className="card"><div className="card-head"><div><h3>Model usage</h3><p>Prompt and generated tokens by model</p></div></div>{Object.entries(usageReport?.models || {}).map(([name,m]) => <div className="capability" key={name}><span><strong>{name}</strong><small className="muted">{fmt(m.requests,0)} requests</small></span><strong>{fmt(m.input+m.output,0)} tokens</strong></div>)}{!Object.keys(usageReport?.models || {}).length ? <p className="empty-line">No recorded model usage for this period.</p> : null}</section></div>
        <section className="card"><div className="card-head"><div><h3>Recent requests</h3><p>Persistent server-side request history</p></div><button onClick={() => refreshUsage()}>Refresh analytics</button></div><RequestTable requests={(usageReport?.requests || []).slice(0,50).map(r=>({time:r.created_at*1000,model:r.model,promptTokens:r.prompt_tokens,outputTokens:r.output_tokens,tps:r.generation_tps,duration:r.duration}))} /></section>
      </div>}
      <footer className="footer">IONEX CONTROL CENTER <span>Ollama · Kaggle · Strata-inspired interface</span></footer>
    </main>
  </div>;
}

function Metric({label,value,note}) { return <section className="metric-card"><span>{label}</span><strong title={String(value)}>{value}</strong><small>{note}</small></section>; }
function Meter({label,value,max,suffix=""}) { const n=Number(value); const p=max ? pct(n/max*100) : 0; return <div className="meter"><div><span>{label}</span><b>{value == null ? "—" : fmt(value) + suffix}</b></div><div className="meter-track"><i style={{width:p+"%"}} /></div></div>; }
function Spark({samples,metric="gpu"}) { if (!samples.length) return <div className="chart-empty">Collecting live samples…</div>; const w=600,h=150; const vals=metric==="speed"?samples.flatMap(s=>[s.generation,s.prompt]).filter(v=>v!=null):samples.flatMap(s=>s.gpu||[]); const max=Math.max(1,...vals); const points=series=>series.map((v,i)=>v==null?"":(i/(Math.max(1,samples.length-1))*w)+","+(h-(Number(v)/max)*h)).filter(Boolean).join(" "); return <svg className="spark" viewBox="0 0 600 150" preserveAspectRatio="none"><line x1="0" y1="75" x2="600" y2="75"/><polyline points={points(samples.map(s=>metric==="speed"?s.generation:s.gpu?.[0]))}/><polyline className="secondary" points={points(samples.map(s=>metric==="speed"?s.prompt:s.gpu?.[1]))}/></svg>; }
function RequestTable({requests}) { return requests.length ? <div className="table-wrap"><table><thead><tr><th>Time</th><th>Model</th><th>Prompt</th><th>Output</th><th>tok/s</th><th>Duration</th></tr></thead><tbody>{requests.map((r,i)=><tr key={i}><td>{new Date(r.time).toLocaleTimeString()}</td><td>{r.model}</td><td>{fmt(r.promptTokens,0)}</td><td>{fmt(r.outputTokens,0)}</td><td>{fmt(r.tps)}</td><td>{fmt(r.duration)} s</td></tr>)}</tbody></table></div> : <p className="empty-line">No requests recorded in this browser session yet.</p>; }

createRoot(document.getElementById("root")).render(<App />);
