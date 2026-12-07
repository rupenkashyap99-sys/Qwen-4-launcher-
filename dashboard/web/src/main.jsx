import React, { useCallback, useEffect, useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import "./style.css";

const API = "";
const initialSettings = { num_ctx: 262144, temperature: 0.7, top_p: 0.8, top_k: 20 };
const fmt = (v, digits = 1) => v == null || !Number.isFinite(Number(v)) ? "—" : Number(v).toLocaleString(undefined, { maximumFractionDigits: digits });
const gb = mib => mib == null ? "—" : (Number(mib) / 1024).toFixed(1);
const pct = v => Math.max(0, Math.min(100, Number(v) || 0));

function App() {
  const [token, setToken] = useState(sessionStorage.getItem("ionex-key") || "");
  const [keyInput, setKeyInput] = useState("");
  const [unlocked, setUnlocked] = useState(false);
  const [page, setPage] = useState("Monitor");
  const [status, setStatus] = useState(null);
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
      setSamples(old => [...old, { at: Date.now(), gpu: (data.gpus || []).map(g => g.utilization), ram: data.memory?.percent }].slice(-48));
    } catch (e) {
      setLive("Disconnected");
      setError(e.message);
    }
  }, [api]);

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
    const timer = setInterval(refresh, 4000);
    return () => clearInterval(timer);
  }, [unlocked, refresh, refreshModels]);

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
    const next = [...messages, { role: "user", content: text }];
    setMessages([...next, { role: "assistant", content: "" }]);
    setPrompt("");
    setSending(true);
    const started = performance.now();
    let answer = "", final = {};
    try {
      const response = await api("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model: selected, messages: next, options: settings }) });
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
      setRequests(old => [{ time: Date.now(), model: selected, promptTokens, outputTokens, tps, duration: seconds }, ...old].slice(0, 20));
    } catch (e) {
      answer = "Request failed: " + e.message;
      setMessages([...next, { role: "assistant", content: answer }]);
    } finally { setSending(false); }
  };

  const gpuTotal = (status?.gpus || []).reduce((n, g) => n + Number(g.memory_total || 0), 0);
  const gpuUsed = (status?.gpus || []).reduce((n, g) => n + Number(g.memory_used || 0), 0);
  const avgGpu = status?.gpus?.length ? status.gpus.reduce((n, g) => n + Number(g.utilization || 0), 0) / status.gpus.length : null;
  const currentModel = models.find(m => m.name === selected);
  const nav = ["Monitor", "Models", "Configuration", "AI Chat", "Usage"];
  const updateSetting = (key, value) => setSettings(old => ({ ...old, [key]: Number(value) }));

  if (!unlocked) return <div className="unlock"><div className="unlock-card"><div className="brand-mark">I</div><p className="eyebrow">IONEX · PRIVATE INSTANCE</p><h1>AI Control Center</h1><p className="muted">Unlock your private Kaggle dashboard.</p><form onSubmit={e => { e.preventDefault(); unlock(keyInput); }}><label>Private API key</label><input type="password" autoComplete="current-password" value={keyInput} onChange={e => setKeyInput(e.target.value)} placeholder="Enter dashboard key" /><button className="primary">Unlock Control Center</button></form>{error && <p className="error">{error}</p>}<p className="tiny">Your key stays in this browser session.</p></div></div>;

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">I</div><div><strong>IONEX</strong><span>AI CONTROL CENTER</span></div></div>
      <div className="side-label">WORKSPACE</div>
      {nav.map((item, i) => <button key={item} className={"nav-item " + (page === item ? "active" : "")} onClick={() => setPage(item)}><span className="nav-icon">{["◫", "▦", "⚙", "⌁", "▤"][i]}</span>{item}</button>)}
      <div className="sidebar-bottom"><span className="live-dot" /> Ollama runtime <small>{status?.ollama?.ok ? "Connected" : "Offline"}</small><button onClick={lock}>Lock dashboard</button></div>
    </aside>
    <main className="main">
      <header className="topbar"><div><span className="eyebrow">IONEX / {page.toUpperCase()}</span><h1>{page}</h1></div><div className="top-actions"><span className="status-pill"><i />{live}</span><button className="icon-button" onClick={() => { refresh(); refreshModels(); }}>↻</button></div></header>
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
        <div className="section-heading"><div><h2>Hardware & performance</h2><p>Live readings from the Kaggle host and Ollama.</p></div><span className="tag">REFRESH · 4 SEC</span></div>
        <div className="gpu-grid">{(status?.gpus || []).map(g => <section className="card gpu-card" key={g.index}><div className="card-head"><div><span className="eyebrow">DEVICE {g.index}</span><h3>{g.name}</h3></div><span className="tag">GPU {g.index + 1}</span></div><div className="gpu-primary"><strong>{fmt(g.utilization, 0)}%</strong><span>GPU utilization</span></div><Meter label="VRAM" value={g.memory_used} max={g.memory_total} suffix="MiB" /><div className="gpu-foot"><span>{fmt(g.temperature, 0)} °C <small>Temperature</small></span><span>{fmt(g.power_w)} W <small>Power draw</small></span><span>{fmt(g.memory_used, 0)} / {fmt(g.memory_total, 0)} <small>MiB VRAM</small></span></div></section>)}</div>
        <div className="two-col"><section className="card"><div className="card-head"><div><h3>Performance history</h3><p>GPU utilization samples from this session</p></div></div><Spark samples={samples} /><div className="legend"><span>GPU 0 / GPU 1 utilization</span><span>{samples.length} samples</span></div></section><section className="card"><div className="card-head"><div><h3>Host resources</h3><p>CPU, system memory and disk</p></div></div><Meter label="CPU load" value={status?.cpu?.percent} max={100} suffix="%" /><Meter label="System RAM" value={status?.memory?.used_gb} max={status?.memory?.total_gb} suffix="GB" /><Meter label="Disk usage" value={status?.disk?.used_gb} max={status?.disk?.total_gb} suffix="GB" /></section></div>
        <section className="card"><div className="card-head"><div><h3>Recent requests</h3><p>Requests sent from this browser session</p></div><span className="tag">{requests.length} / 20</span></div><RequestTable requests={requests} /></section>
      </div>}
      {page === "Models" && <div className="content two-col">
        <section className="card"><div className="card-head"><div><h3>Installed models</h3><p>Models available in the Ollama model store</p></div><button onClick={() => refreshModels()}>Refresh</button></div>
          <div className="model-list">{models.map(m => <button key={m.name} className={"model-row " + (selected === m.name ? "selected" : "")} onClick={() => setSelected(m.name)}><span className="model-glyph">AI</span><span><strong>{m.name}</strong><small>{fmt(m.size_gb)} GB · Ollama model</small></span><span className="chevron">›</span></button>)}</div>
          <div className="actions"><button className="primary" disabled={!selected} onClick={() => runAction("Load model", "/api/models/load", { model: selected })}>Load model</button><button disabled={!selected} onClick={() => runAction("Unload model", "/api/models/unload", { model: selected })}>Unload</button><button className="danger" disabled={!selected || !window.confirm} onClick={() => { if (window.confirm("Delete " + selected + " from the Ollama model store?")) runAction("Delete model", "/api/models/delete", { model: selected }); }}>Delete</button></div>
        </section>
        <section className="card"><div className="card-head"><div><h3>Download a model</h3><p>Pull an Ollama model tag</p></div></div><label>Model tag<input id="pull-tag" placeholder="model:tag" /></label><button className="primary full" onClick={() => { const el = document.getElementById("pull-tag"); if (el.value.trim()) runAction("Pull model", "/api/models/pull", { model: el.value.trim() }); }}>Start download</button><p className="job-status">{job || "No active model task"}</p><div className="divider" /><h3>Selected model</h3><p className="muted">{selected || "Choose an installed model"}</p><p className="tiny">Model loading and memory placement are performed by Ollama.</p></section>
      </div>}
      {page === "Configuration" && <div className="content two-col">
        <section className="card"><div className="card-head"><div><h3>Inference parameters</h3><p>Applied to subsequent chat requests</p></div></div>
          <label>Context length<select value={settings.num_ctx} onChange={e => updateSetting("num_ctx", e.target.value)}>{[32768,65536,131072,262144,524288,1048576].map(n => <option key={n} value={n}>{n >= 1048576 ? "1M" : (n/1024)+"K"}</option>)}</select></label>
          <label>Temperature <b>{settings.temperature.toFixed(2)}</b><input type="range" min="0" max="2" step="0.05" value={settings.temperature} onChange={e => updateSetting("temperature", e.target.value)} /></label>
          <label>Top-P <b>{settings.top_p.toFixed(2)}</b><input type="range" min="0" max="1" step="0.05" value={settings.top_p} onChange={e => updateSetting("top_p", e.target.value)} /></label>
          <label>Top-K <b>{settings.top_k}</b><input type="number" min="1" max="200" value={settings.top_k} onChange={e => updateSetting("top_k", e.target.value)} /></label>
          <button className="primary full" onClick={() => setSettingsNote("Saved for the next chat request. Ollama applies these options per request.")}>Apply settings</button><p className="job-status">{settingsNote}</p>
        </section>
        <section className="card"><div className="card-head"><div><h3>Model capabilities</h3><p>Detected from Ollama model metadata</p></div></div><div className="capability"><span>Native context</span><strong>{capability.native_context ? fmt(capability.native_context,0) + " tokens" : "Not reported"}</strong></div><div className="capability"><span>MTP metadata</span><strong>{capability.mtp_supported ? "Detected" : "Not detected"}</strong></div><p className="tiny">MTP, KV-cache precision and manual GPU placement controls are not exposed unless the running Ollama model/backend confirms support.</p></section>
      </div>}
      {page === "AI Chat" && <div className="content"><section className="card chat-card"><div className="card-head"><div><h3>Ionex AI Chat</h3><p>{selected || "Select an installed model in Models"}</p></div><span className="tag">{sending ? "GENERATING" : "READY"}</span></div><div className="chat-messages">{messages.length ? messages.map((m,i) => <div key={i} className={"chat-message " + m.role}><span>{m.role === "user" ? "YOU" : "QWEN"}</span><p>{m.content || (sending ? "Generating…" : "")}</p></div>) : <div className="empty-state"><div className="model-glyph">AI</div><h3>Start a conversation</h3><p>Your prompts are sent to the selected local Ollama model.</p></div>}</div><form className="chat-compose" onSubmit={e => { e.preventDefault(); send(); }}><textarea value={prompt} onChange={e => setPrompt(e.target.value)} placeholder="Message your model…" rows="2" disabled={sending || !selected} /><button className="primary" disabled={sending || !selected || !prompt.trim()}>Send ↗</button></form><div className="chat-stats"><span>{lastRate == null ? "Tokens/sec —" : fmt(lastRate) + " tokens/sec"}</span><span>Prompt + output tokens: {fmt(usage.promptTokens + usage.outputTokens,0)}</span><button onClick={() => setMessages([])}>Clear chat</button></div></section></div>}
      {page === "Usage" && <div className="content">
        <div className="metric-grid"><Metric label="CHAT MESSAGES" value={fmt(usage.messages,0)} note="This browser session" /><Metric label="PROMPT TOKENS" value={fmt(usage.promptTokens,0)} note="Reported by Ollama" /><Metric label="OUTPUT TOKENS" value={fmt(usage.outputTokens,0)} note="Reported by Ollama" /><Metric label="INSTALLED MODELS" value={fmt(models.length,0)} note="Available in Ollama store" /></div>
        <div className="two-col"><section className="card"><h3>Model usage</h3><div className="model-list">{models.map(m => <div className="model-row static" key={m.name}><span className="model-glyph">AI</span><span><strong>{m.name}</strong><small>{fmt(m.size_gb)} GB</small></span></div>)}</div></section><section className="card"><h3>Token activity</h3><Spark samples={samples} /><p className="tiny">Usage figures are collected during this browser session; no historical usage is claimed before collection begins.</p></section></div>
      </div>}
      <footer className="footer">IONEX CONTROL CENTER <span>Ollama · Kaggle · Strata-inspired interface</span></footer>
    </main>
  </div>;
}

function Metric({label,value,note}) { return <section className="metric-card"><span>{label}</span><strong title={String(value)}>{value}</strong><small>{note}</small></section>; }
function Meter({label,value,max,suffix=""}) { const n=Number(value); const p=max ? pct(n/max*100) : 0; return <div className="meter"><div><span>{label}</span><b>{value == null ? "—" : fmt(value) + suffix}</b></div><div className="meter-track"><i style={{width:p+"%"}} /></div></div>; }
function Spark({samples}) { if (!samples.length) return <div className="chart-empty">Collecting live samples…</div>; const w=600,h=150; const points=series=>series.map((v,i)=>v==null?"":(i/(Math.max(1,samples.length-1))*w)+","+(h-pct(v)/100*h)).filter(Boolean).join(" "); return <svg className="spark" viewBox="0 0 600 150" preserveAspectRatio="none"><line x1="0" y1="75" x2="600" y2="75"/><polyline points={points(samples.map(s=>s.gpu?.[0]))}/><polyline className="secondary" points={points(samples.map(s=>s.gpu?.[1]))}/></svg>; }
function RequestTable({requests}) { return requests.length ? <div className="table-wrap"><table><thead><tr><th>Time</th><th>Model</th><th>Prompt</th><th>Output</th><th>tok/s</th><th>Duration</th></tr></thead><tbody>{requests.map((r,i)=><tr key={i}><td>{new Date(r.time).toLocaleTimeString()}</td><td>{r.model}</td><td>{fmt(r.promptTokens,0)}</td><td>{fmt(r.outputTokens,0)}</td><td>{fmt(r.tps)}</td><td>{fmt(r.duration)} s</td></tr>)}</tbody></table></div> : <p className="empty-line">No requests recorded in this browser session yet.</p>; }

createRoot(document.getElementById("root")).render(<App />);
