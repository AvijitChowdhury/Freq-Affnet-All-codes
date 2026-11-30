import { useState, useEffect, useRef, useCallback } from "react";

// ═══════════════════════════════════════════════════════════════════════════════
//  MotorDiag — real-time acoustic fault diagnosis (Freq-AFFNet / FNL-CNN)
//  Every number shown comes from the backend models or from the live audio signal.
// ═══════════════════════════════════════════════════════════════════════════════

const DEFAULT_API = process.env.REACT_APP_API_URL || "http://localhost:8000";

const FAULT_COLORS = {
  "Bearing": "#f59e0b", "Blocking Cooling Fan": "#f97316", "Blocking the Rotor": "#ef4444",
  "Broken Bar": "#dc2626", "Normal": "#22c55e", "Short Circuit Fault": "#a855f7",
  "Abnormal": "#ef4444", "Low Quality Clip": "#64748b",
};
const PALETTE = ["#3b82f6", "#f59e0b", "#a855f7", "#ef4444", "#06b6d4", "#22c55e", "#f97316", "#64748b"];
const SEVERITY_MAP = {
  "Bearing": "Medium", "Blocking Cooling Fan": "Medium", "Blocking the Rotor": "High",
  "Broken Bar": "High", "Normal": "None", "Short Circuit Fault": "Critical", "Abnormal": "High",
  "Low Quality Clip": "None",
};
const SEVERITY_COLOR = { Critical: "#dc2626", High: "#ef4444", Medium: "#f59e0b", Warning: "#f97316", None: "#22c55e" };
const FAULT_DESCRIPTIONS = {
  "Bearing": "Acoustic pattern consistent with a bearing fault (periodic impulsive components).",
  "Blocking Cooling Fan": "Acoustic pattern consistent with a blocked cooling fan (changed airflow noise).",
  "Blocking the Rotor": "Acoustic pattern consistent with a blocked rotor (abnormal load).",
  "Broken Bar": "Acoustic pattern consistent with a broken rotor bar (modulated components).",
  "Normal": "No fault pattern recognised by the model.",
  "Short Circuit Fault": "Acoustic pattern consistent with a stator short-circuit fault.",
  "Abnormal": "The recording differs from the normal operating sound learned by the model.",
  "Low Quality Clip": "The recording is too noisy or too quiet for a reliable decision.",
};
const colorOf = (c, i = 0) => FAULT_COLORS[c] || PALETTE[i % PALETTE.length];
const severityOf = (c) => SEVERITY_MAP[c] || (c === "Normal" ? "None" : "High");
const nowStr = () => new Date().toLocaleTimeString([], { hour12: false });

const NAV_ITEMS = [
  { id: "dashboard", icon: "⊞", label: "Dashboard" },
  { id: "upload", icon: "🎵", label: "Audio Upload" },
  { id: "realtime", icon: "◉", label: "Real-Time Monitor" },
  { id: "spectrogram", icon: "≋", label: "Spectrogram" },
  { id: "history", icon: "▤", label: "History & Logs" },
  { id: "alerts", icon: "🔔", label: "Alerts" },
  { id: "settings", icon: "⚙", label: "Settings" },
  { id: "about", icon: "ℹ", label: "About" },
];

const loadSettings = () => {
  try { return JSON.parse(localStorage.getItem("motordiag-settings")) || {}; } catch { return {}; }
};

// ═══════════════════════════════════════════════════════════════════════════════
//  AUDIO HELPERS
// ═══════════════════════════════════════════════════════════════════════════════
function encodeWav(samples, sampleRate) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); w(8, "WAVE"); w(12, "fmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

async function postPredict(api, model, blob, filename, spectrogram = true) {
  const fd = new FormData();
  fd.append("file", blob, filename);
  const q = new URLSearchParams({ spectrogram: spectrogram ? "true" : "false" });
  if (model) q.set("model", model);
  const res = await fetch(`${api}/predict?${q}`, { method: "POST", body: fd });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

// ═══════════════════════════════════════════════════════════════════════════════
//  CANVAS COMPONENTS (all driven by real data)
// ═══════════════════════════════════════════════════════════════════════════════
function LiveWaveform({ analyser, height = 90 }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext("2d"); if (!ctx) return;
    const W = c.width, H = c.height;
    let frame;
    const data = analyser ? new Float32Array(analyser.fftSize) : null;
    const draw = () => {
      ctx.fillStyle = "#050d1a"; ctx.fillRect(0, 0, W, H);
      ctx.strokeStyle = "rgba(255,255,255,0.06)"; ctx.beginPath(); ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2); ctx.stroke();
      if (analyser) {
        analyser.getFloatTimeDomainData(data);
        ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1.3; ctx.beginPath();
        for (let x = 0; x < W; x++) {
          const y = H / 2 - data[Math.floor((x / W) * data.length)] * H * 0.45;
          x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.stroke();
      } else {
        ctx.fillStyle = "#334155"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
        ctx.fillText("No live audio — start the Real-Time Monitor", W / 2, H / 2 - 6);
      }
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [analyser]);
  return <canvas ref={ref} width={600} height={height} style={{ width: "100%", height: "100%", display: "block" }} />;
}

function inferno(v) {
  const stops = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
  const x = Math.max(0, Math.min(1, v)) * (stops.length - 1), i = Math.floor(x), f = x - i;
  const a = stops[i], b = stops[Math.min(i + 1, stops.length - 1)];
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(a[1] + (b[1] - a[1]) * f)},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
}

function LiveSpectrogram({ analyser, height = 150 }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext("2d"); if (!ctx) return;
    const W = c.width, H = c.height;
    ctx.fillStyle = "#050a14"; ctx.fillRect(0, 0, W, H);
    if (!analyser) {
      ctx.fillStyle = "#334155"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("No live audio — start the Real-Time Monitor", W / 2, H / 2);
      return;
    }
    const bins = new Uint8Array(analyser.frequencyBinCount);
    const maxBin = Math.min(bins.length, Math.round((8000 / (analyser.context.sampleRate / 2)) * bins.length));
    let frame;
    const draw = () => {
      analyser.getByteFrequencyData(bins);
      ctx.drawImage(c, -1, 0);
      for (let y = 0; y < H; y++) {
        const k = Math.floor(Math.pow(1 - y / H, 2) * maxBin);   // more rows for low frequencies
        ctx.fillStyle = inferno(bins[k] / 255);
        ctx.fillRect(W - 1, y, 1, 1);
      }
      frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [analyser]);
  return <canvas ref={ref} width={480} height={height} style={{ width: "100%", height: "100%", display: "block", borderRadius: 4 }} />;
}

function AudioWaveformStatic({ audioData }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!ref.current || !audioData) return;
    const c = ref.current, ctx = c.getContext("2d"), W = c.width, H = c.height;
    ctx.fillStyle = "#050d1a"; ctx.fillRect(0, 0, W, H);
    const spp = Math.ceil(audioData.length / W);
    let peak = 1e-9;
    for (let i = 0; i < audioData.length; i += 16) peak = Math.max(peak, Math.abs(audioData[i]));
    ctx.strokeStyle = "#22c55e"; ctx.lineWidth = 1; ctx.beginPath();
    for (let x = 0; x < W; x++) {
      let max = 0, min = 0;
      for (let i = x * spp; i < Math.min((x + 1) * spp, audioData.length); i++) {
        if (audioData[i] > max) max = audioData[i];
        if (audioData[i] < min) min = audioData[i];
      }
      ctx.moveTo(x, H / 2 - (max / peak) * H * 0.45);
      ctx.lineTo(x, H / 2 - (min / peak) * H * 0.45);
    }
    ctx.stroke();
  }, [audioData]);
  return <canvas ref={ref} width={600} height={110} style={{ width: "100%", height: "100%", display: "block" }} />;
}

function MelSpectrogramCanvas({ mel }) {
  const ref = useRef(null);
  useEffect(() => {
    if (!ref.current || !mel) return;
    const c = ref.current, ctx = c.getContext("2d"), W = c.width, H = c.height;
    const db = mel.db, nM = db.length, nT = db[0].length;
    const cw = W / nT, ch = H / nM;
    for (let t = 0; t < nT; t++)
      for (let m = 0; m < nM; m++) {
        ctx.fillStyle = inferno((db[m][t] + 80) / 80);
        ctx.fillRect(t * cw, (nM - 1 - m) * ch, Math.ceil(cw) + 1, Math.ceil(ch) + 1);
      }
  }, [mel]);
  return <canvas ref={ref} width={600} height={200} style={{ width: "100%", height: "100%", display: "block", borderRadius: 4 }} />;
}

function ProbHistoryChart({ history, classes, height = 175 }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const ctx = c.getContext("2d"); if (!ctx) return;
    const W = c.width, H = c.height;
    const PL = 34, PT = 8, PB = 22, CW = W - PL - 6, CH = H - PT - PB;
    ctx.fillStyle = "#0d1b2e"; ctx.fillRect(0, 0, W, H);
    [0, 0.25, 0.5, 0.75, 1].forEach(v => {
      const y = PT + (1 - v) * CH;
      ctx.strokeStyle = "rgba(255,255,255,0.05)"; ctx.beginPath(); ctx.moveTo(PL, y); ctx.lineTo(W - 6, y); ctx.stroke();
      ctx.fillStyle = "#5a6782"; ctx.font = "9px sans-serif"; ctx.textAlign = "right"; ctx.fillText(v.toFixed(2), PL - 3, y + 3);
    });
    const pts = history.slice(-60);
    if (pts.length === 0) {
      ctx.fillStyle = "#334155"; ctx.font = "11px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("No predictions yet", PL + CW / 2, PT + CH / 2); return;
    }
    [pts[0].time, pts[pts.length - 1].time].forEach((lbl, i) => {
      ctx.fillStyle = "#5a6782"; ctx.font = "9px sans-serif"; ctx.textAlign = i ? "right" : "left";
      ctx.fillText(lbl, i ? W - 6 : PL, H - 5);
    });
    classes.forEach((cls, ci) => {
      ctx.strokeStyle = colorOf(cls, ci); ctx.lineWidth = 1.8; ctx.beginPath();
      pts.forEach((p, i) => {
        const x = PL + (pts.length === 1 ? CW : (i / (pts.length - 1)) * CW);
        const y = PT + (1 - (p.probs[cls] ?? 0)) * CH;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.stroke();
    });
  }, [history, classes]);
  return (
    <div style={{ height: "100%", display: "flex", flexDirection: "column" }}>
      <canvas ref={ref} width={420} height={height} style={{ width: "100%", flex: 1, display: "block" }} />
      <div style={{ display: "flex", gap: 10, flexWrap: "wrap", padding: "3px 6px" }}>
        {classes.map((c, i) => (
          <div key={c} style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <div style={{ width: 18, height: 2, background: colorOf(c, i) }} />
            <span style={{ fontSize: 9, color: "#8898aa" }}>{c}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function HealthRing({ pNormal }) {
  const pct = pNormal == null ? null : Math.round(pNormal * 100);
  const r = 52, c = 2 * Math.PI * r;
  const col = pct == null ? "#475569" : pct > 65 ? "#22c55e" : pct > 35 ? "#f59e0b" : "#ef4444";
  return (
    <div style={{ position: "relative", width: 136, height: 136 }}>
      <svg width="136" height="136" style={{ transform: "rotate(-90deg)" }}>
        <circle cx="68" cy="68" r={r} fill="none" stroke="#1e2d45" strokeWidth="13" />
        {pct != null && <circle cx="68" cy="68" r={r} fill="none" stroke={col} strokeWidth="13"
          strokeDasharray={`${(pct / 100) * c} ${c}`} style={{ transition: "stroke-dasharray .6s" }} />}
      </svg>
      <div style={{ position: "absolute", inset: 0, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center" }}>
        <span style={{ fontSize: 26, fontWeight: 800, color: col }}>{pct == null ? "–" : `${pct}%`}</span>
        <span style={{ fontSize: 10, color: "#64748b" }}>P(Normal)</span>
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
//  UI SUB-COMPONENTS
// ═══════════════════════════════════════════════════════════════════════════════
function Card({ title, children, style = {} }) {
  return (
    <div style={{ background: "#0d1b2e", border: "1px solid #1a3a5c", borderRadius: 8, padding: "13px 15px", ...style }}>
      {title && <div style={{ fontSize: 11, color: "#64748b", fontWeight: 700, marginBottom: 10, letterSpacing: "0.05em" }}>{title}</div>}
      {children}
    </div>
  );
}
function PageTitle({ children }) {
  return <h2 style={{ margin: 0, fontSize: 18, fontWeight: 700, color: "#f1f5f9", borderBottom: "1px solid #1a2f4a", paddingBottom: 10 }}>{children}</h2>;
}
function AlertRow({ time, msg, severity }) {
  return (
    <div style={{ display: "flex", alignItems: "center", padding: "8px 0", borderBottom: "1px solid #0f2035", gap: 8 }}>
      <span style={{ fontSize: 11, color: "#55657a", fontFamily: "monospace", minWidth: 60 }}>{time}</span>
      <span style={{ fontSize: 12, color: "#cbd5e1", flex: 1 }}>{msg}</span>
      <span style={{ fontSize: 10, fontWeight: 700, color: "white", background: SEVERITY_COLOR[severity] || "#475569", padding: "2px 9px", borderRadius: 4, minWidth: 56, textAlign: "center" }}>{severity}</span>
    </div>
  );
}
function StatBox({ label, value, color = "#22c55e" }) {
  return (
    <div style={{ padding: "8px 10px", background: "#050d1a", borderRadius: 5, border: "1px solid #0f2035" }}>
      <div style={{ fontSize: 9, color: "#55657a", marginBottom: 3 }}>{label}</div>
      <div style={{ fontSize: 13, color, fontWeight: 700, fontFamily: "monospace" }}>{value}</div>
    </div>
  );
}
function ProbBar({ label, value, isTop, index }) {
  const color = colorOf(label, index);
  return (
    <div style={{ marginBottom: 7 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
        <span style={{ fontSize: 11, color: isTop ? color : "#64748b", fontWeight: isTop ? 700 : 400 }}>{label}</span>
        <span style={{ fontSize: 11, color: isTop ? color : "#475569", fontFamily: "monospace" }}>{(value * 100).toFixed(1)}%</span>
      </div>
      <div style={{ height: 5, background: "#0f2035", borderRadius: 3, overflow: "hidden" }}>
        <div style={{ height: "100%", width: `${value * 100}%`, background: isTop ? color : "#1e3a5f", transition: "width .4s" }} />
      </div>
    </div>
  );
}
const btn = (bg, outline = false) => ({
  padding: "8px 14px", background: outline ? "transparent" : bg, color: outline ? bg : "white",
  border: `1px solid ${bg}`, borderRadius: 6, cursor: "pointer", fontSize: 12, fontWeight: 600,
});
const selectStyle = { width: "100%", padding: "8px 10px", background: "#050d1a", color: "#f1f5f9", border: "1px solid #1e3a5f", borderRadius: 5, fontSize: 12 };

function ResultPanel({ result }) {
  if (!result) return (
    <div style={{ padding: "40px 20px", textAlign: "center", background: "#050d1a", borderRadius: 6 }}>
      <div style={{ fontSize: 28, marginBottom: 8, opacity: 0.4 }}>📊</div>
      <div style={{ fontSize: 12, color: "#334155" }}>No prediction yet</div>
    </div>
  );
  const fc = colorOf(result.predictedClass), sev = severityOf(result.predictedClass);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ background: `${fc}14`, border: `1px solid ${fc}44`, borderRadius: 7, padding: 14 }}>
        <div style={{ fontSize: 10, color: fc, fontWeight: 700, letterSpacing: "0.1em", marginBottom: 6 }}>PREDICTED CONDITION · {result.modelName}</div>
        <div style={{ fontSize: 22, fontWeight: 800, color: fc, marginBottom: 8 }}>{result.predictedClass}</div>
        <div style={{ fontSize: 11, color: "#94a3b8", lineHeight: 1.6 }}>
          Confidence <b style={{ color: fc }}>{(result.confidence * 100).toFixed(1)}%</b> · Severity <b style={{ color: SEVERITY_COLOR[sev] }}>{sev}</b>
          {" · "}{result.windows} window(s) of {result.windowSec} s · {result.processingMs} ms
        </div>
        <div style={{ fontSize: 11, color: "#6b7280", marginTop: 8 }}>{FAULT_DESCRIPTIONS[result.predictedClass] || ""}</div>
      </div>
      <div>
        <div style={{ fontSize: 10, color: "#64748b", fontWeight: 700, marginBottom: 8 }}>CLASS PROBABILITIES</div>
        {Object.entries(result.allPredictions).sort(([, a], [, b]) => b - a).map(([cls, p], i) =>
          <ProbBar key={cls} label={cls} value={p} index={i} isTop={cls === result.predictedClass} />)}
      </div>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════════════════════════
//  MAIN APP
// ═══════════════════════════════════════════════════════════════════════════════
export default function App() {
  const saved = loadSettings();
  const [nav, setNav] = useState("dashboard");
  const [settings, setSettings] = useState({
    api: saved.api || DEFAULT_API, model: saved.model || "", hop: saved.hop || "2",
    alertThreshold: saved.alertThreshold || "0.60", consecutive: saved.consecutive || "2",
    notifications: saved.notifications || false,
  });
  const [backend, setBackend] = useState({ status: "connecting", models: [], unavailable: {} });
  const [clock, setClock] = useState(nowStr());
  const [alerts, setAlerts] = useState([]);
  const [history, setHistory] = useState([]);     // every prediction of this session
  const [last, setLast] = useState(null);         // last prediction (upload or live)
  const [lastMel, setLastMel] = useState(null);

  // upload
  const [audioFile, setAudioFile] = useState(null);
  const [audioData, setAudioData] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [procStep, setProcStep] = useState("");
  const fileRef = useRef(null);

  // live monitor
  const [live, setLive] = useState(false);
  const [liveSource, setLiveSource] = useState("mic");
  const [liveFile, setLiveFile] = useState(null);
  const [analyser, setAnalyser] = useState(null);
  const [liveResult, setLiveResult] = useState(null);
  const [liveInfo, setLiveInfo] = useState({ buffered: 0, latency: null, sent: 0, error: "" });
  const liveRef = useRef({});
  const streakRef = useRef({ cls: null, n: 0 });

  useEffect(() => { localStorage.setItem("motordiag-settings", JSON.stringify(settings)); }, [settings]);
  useEffect(() => { const id = setInterval(() => setClock(nowStr()), 1000); return () => clearInterval(id); }, []);

  const refreshBackend = useCallback(async () => {
    try {
      const r = await fetch(`${settings.api}/models`);
      const j = await r.json();
      setBackend({ status: j.models.length ? "ok" : "no_model", models: j.models, unavailable: j.unavailable || {} });
      setSettings(s => (s.model && j.models.some(m => m.id === s.model)) ? s : { ...s, model: j.default || "" });
    } catch {
      setBackend({ status: "offline", models: [], unavailable: {} });
    }
  }, [settings.api]);
  useEffect(() => { refreshBackend(); }, [refreshBackend]);

  const activeModel = backend.models.find(m => m.id === settings.model) || backend.models[0];
  const classes = activeModel ? activeModel.classes : [];

  const pushAlert = useCallback((msg, severity) => {
    setAlerts(prev => [{ id: Date.now() + Math.random(), time: nowStr(), msg, severity }, ...prev].slice(0, 200));
    if (settings.notifications && "Notification" in window && Notification.permission === "granted")
      new Notification("MotorDiag alert", { body: msg });
  }, [settings.notifications]);

  const record = useCallback((res, source) => {
    const entry = { id: Date.now() + Math.random(), time: nowStr(), source, model: res.modelName, cls: res.predictedClass,
                    conf: res.confidence, probs: res.allPredictions, ms: res.processingMs };
    setHistory(h => [...h, entry].slice(-2000));
    setLast(res);
    if (res.melSpectrogram) setLastMel(res.melSpectrogram);
    // alert after N consecutive confident non-normal predictions
    const thr = parseFloat(settings.alertThreshold), need = parseInt(settings.consecutive, 10);
    const s = streakRef.current;
    if (res.predictedClass !== "Normal" && res.confidence >= thr) {
      s.n = s.cls === res.predictedClass ? s.n + 1 : 1; s.cls = res.predictedClass;
      if (s.n === need || source === "upload")
        pushAlert(`${res.predictedClass} detected (${(res.confidence * 100).toFixed(1)}%, ${source}, ${res.modelName})`, severityOf(res.predictedClass));
    } else { s.n = 0; s.cls = null; }
  }, [settings.alertThreshold, settings.consecutive, pushAlert]);

  // ── upload ────────────────────────────────────────────────────────────────
  const handleUpload = async (file) => {
    if (!file) return;
    if (!file.type.startsWith("audio") && !file.name.match(/\.(wav|mp3|ogg|m4a|flac|aac)$/i)) {
      alert("Please upload an audio file (WAV, MP3, OGG, M4A, FLAC)"); return;
    }
    setAudioFile(file); setUploadResult(null); setAudioData(null); setProcessing(true);
    try {
      setProcStep("📖 Decoding audio for display...");
      try {
        const ac = new (window.AudioContext || window.webkitAudioContext)();
        const buf = await ac.decodeAudioData(await file.arrayBuffer());
        setAudioData(buf.getChannelData(0).slice()); ac.close();
      } catch { /* display only */ }
      setProcStep(`⚡ Classifying with ${activeModel ? activeModel.name : "default model"}...`);
      const res = await postPredict(settings.api, settings.model, file, file.name, true);
      setUploadResult(res); record(res, "upload");
      setProcStep("✅ Analysis complete");
    } catch (err) {
      setProcStep(err.message.includes("fetch") ? `❌ Cannot reach the backend at ${settings.api}. Is it running?` : `❌ ${err.message}`);
    } finally { setProcessing(false); }
  };

  // ── live monitor ──────────────────────────────────────────────────────────
  const stopLive = useCallback(() => {
    const L = liveRef.current;
    clearInterval(L.timer);
    try { L.proc && L.proc.disconnect(); } catch {}
    try { L.src && L.src.stop && L.src.stop(); } catch {}
    (L.stream ? L.stream.getTracks() : []).forEach(t => t.stop());
    try { L.ctx && L.ctx.close(); } catch {}
    liveRef.current = {};
    setAnalyser(null); setLive(false);
  }, []);
  useEffect(() => stopLive, [stopLive]);

  const startLive = async () => {
    if (!activeModel) { alert("No model loaded on the backend"); return; }
    try {
      const ctx = new (window.AudioContext || window.webkitAudioContext)();
      const sr = ctx.sampleRate, maxLen = Math.ceil(sr * Math.max(activeModel.windowSec, 12));
      const ring = new Float32Array(maxLen);
      const L = { ctx, ring, write: 0, filled: 0, busy: false };
      let src;
      if (liveSource === "mic") {
        L.stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
        src = ctx.createMediaStreamSource(L.stream);
      } else {
        if (!liveFile) { alert("Choose a recording to stream"); ctx.close(); return; }
        const buf = await ctx.decodeAudioData(await liveFile.arrayBuffer());
        src = ctx.createBufferSource(); src.buffer = buf; src.loop = true; src.start();
        L.src = src;
      }
      const an = ctx.createAnalyser(); an.fftSize = 2048; an.smoothingTimeConstant = 0.2;
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (e) => {
        const x = e.inputBuffer.getChannelData(0);
        for (let i = 0; i < x.length; i++) { ring[L.write] = x[i]; L.write = (L.write + 1) % maxLen; }
        L.filled = Math.min(maxLen, L.filled + x.length);
        if (liveSource === "file") e.outputBuffer.getChannelData(0).set(x);
      };
      src.connect(an); src.connect(proc);
      const sink = ctx.createGain(); sink.gain.value = liveSource === "file" ? 1 : 0;
      proc.connect(sink); sink.connect(ctx.destination);
      L.proc = proc;
      const hopMs = parseFloat(settings.hop) * 1000, model = settings.model, api = settings.api;
      L.timer = setInterval(async () => {
        const n = Math.min(L.filled, Math.round(sr * activeModel.windowSec));
        setLiveInfo(i => ({ ...i, buffered: L.filled / sr }));
        if (L.busy || n < sr * 1.0) return;              // need at least 1 s of audio
        const out = new Float32Array(n);
        for (let i = 0; i < n; i++) out[i] = ring[(L.write - n + i + maxLen) % maxLen];
        L.busy = true;
        const t0 = performance.now();
        try {
          const res = await postPredict(api, model, encodeWav(out, sr), "live.wav", false);
          setLiveResult(res); record(res, liveSource === "mic" ? "microphone" : "file stream");
          setLiveInfo(i => ({ ...i, latency: Math.round(performance.now() - t0), sent: i.sent + 1, error: "" }));
        } catch (err) {
          setLiveInfo(i => ({ ...i, error: err.message }));
        } finally { L.busy = false; }
      }, hopMs);
      liveRef.current = L;
      streakRef.current = { cls: null, n: 0 };
      setAnalyser(an); setLive(true); setLiveInfo({ buffered: 0, latency: null, sent: 0, error: "" });
    } catch (err) {
      alert(`Cannot start live audio: ${err.message}`);
      stopLive();
    }
  };

  const fault = last ? last.predictedClass : null;
  const faultColor = fault ? colorOf(fault) : "#475569";
  const severity = fault ? severityOf(fault) : "None";
  const liveHistory = history.filter(h => h.source !== "upload");
  const histForChart = liveHistory.length ? liveHistory : history;

  // ── pages ─────────────────────────────────────────────────────────────────
  const renderPage = () => {
    switch (nav) {
      case "dashboard": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>Motor Health Overview</PageTitle>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
            <Card>
              <div style={{ fontSize: 11, color: "#64748b", fontWeight: 600, marginBottom: 8 }}>Latest Prediction</div>
              <div style={{ fontSize: 22, fontWeight: 800, color: faultColor, marginBottom: 4 }}>{fault || "—"}</div>
              <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 12 }}>
                Severity: <span style={{ color: SEVERITY_COLOR[severity], fontWeight: 700 }}>{fault ? severity : "—"}</span>
              </div>
              <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>Confidence</div>
              <div style={{ height: 6, background: "#0f2035", borderRadius: 3, marginBottom: 4 }}>
                <div style={{ height: "100%", width: `${last ? last.confidence * 100 : 0}%`, background: faultColor, borderRadius: 3, transition: "width .6s" }} />
              </div>
              <div style={{ fontSize: 12, color: faultColor, fontWeight: 700, textAlign: "right" }}>{last ? `${(last.confidence * 100).toFixed(1)}%` : "—"}</div>
              <div style={{ fontSize: 10, color: "#475569", marginTop: 6 }}>{last ? last.modelName : "Upload a file or start the monitor"}</div>
            </Card>
            <Card style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
              <div style={{ fontSize: 11, color: "#64748b", fontWeight: 600, marginBottom: 8, alignSelf: "flex-start" }}>Health Indicator</div>
              <HealthRing pNormal={last && last.allPredictions.Normal !== undefined ? last.allPredictions.Normal : null} />
            </Card>
            <Card>
              <div style={{ fontSize: 11, color: "#64748b", fontWeight: 600, marginBottom: 8 }}>Live Audio {live ? "● recording" : ""}</div>
              <div style={{ height: 80, background: "#050d1a", borderRadius: 5, overflow: "hidden", marginBottom: 10 }}><LiveWaveform analyser={analyser} height={80} /></div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
                <StatBox label="Predictions (session)" value={history.length} color="#0ea5e9" />
                <StatBox label="Alerts (session)" value={alerts.length} color="#ef4444" />
              </div>
            </Card>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Card title="CLASS PROBABILITIES OVER TIME (LAST 60 PREDICTIONS)">
              <div style={{ height: 215 }}><ProbHistoryChart history={histForChart} classes={classes} /></div>
            </Card>
            <Card title="LIVE SPECTROGRAM (MICROPHONE / STREAM, 0–8 kHz)">
              <div style={{ height: 215 }}><LiveSpectrogram analyser={analyser} height={215} /></div>
            </Card>
          </div>
          <Card title="RECENT ALERTS">
            {alerts.length ? alerts.slice(0, 5).map(a => <AlertRow key={a.id} {...a} />)
              : <div style={{ fontSize: 12, color: "#334155", padding: 12 }}>No alerts in this session</div>}
          </Card>
        </div>
      );

      case "upload": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>Audio Upload &amp; Fault Detection</PageTitle>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Card title={`UPLOAD AUDIO FILE · MODEL: ${activeModel ? activeModel.name : "none"}`}>
              <div onClick={() => fileRef.current?.click()} onDragOver={e => e.preventDefault()}
                onDrop={e => { e.preventDefault(); handleUpload(e.dataTransfer.files[0]); }}
                style={{ border: "2px dashed #1e3a5f", borderRadius: 8, padding: 36, textAlign: "center", cursor: "pointer", background: "#050d1a", marginBottom: 12 }}>
                <input ref={fileRef} type="file" accept="audio/*,.wav,.mp3,.flac,.ogg" style={{ display: "none" }}
                  onChange={e => { handleUpload(e.target.files[0]); e.target.value = ""; }} />
                <div style={{ fontSize: 36, marginBottom: 10 }}>🎵</div>
                <div style={{ fontSize: 13, color: "#64748b", marginBottom: 5 }}>Drop a motor recording or click to browse</div>
                <div style={{ fontSize: 10, color: "#334155", letterSpacing: "0.08em" }}>WAV · MP3 · OGG · FLAC</div>
              </div>
              {audioFile && <div style={{ fontSize: 12, color: "#94a3b8", marginBottom: 10 }}>✓ {audioFile.name} · {(audioFile.size / 1024).toFixed(0)} KB</div>}
              {procStep && (
                <div style={{ padding: 10, background: "#050d1a", border: "1px solid #1e3a5f", borderRadius: 6, fontSize: 12,
                  color: procStep.startsWith("❌") ? "#ef4444" : procStep.startsWith("✅") ? "#22c55e" : "#0ea5e9" }}>
                  {processing ? "⏳ " : ""}{procStep}
                </div>
              )}
            </Card>
            <Card title="DETECTION RESULT"><ResultPanel result={uploadResult} /></Card>
          </div>
          {uploadResult && (
            <Card title="AUDIO WAVEFORM AND SIGNAL STATISTICS">
              <div style={{ height: 110, background: "#050d1a", borderRadius: 6, overflow: "hidden", marginBottom: 10 }}>
                {audioData ? <AudioWaveformStatic audioData={audioData} /> : <div style={{ color: "#334155", fontSize: 11, padding: 40, textAlign: "center" }}>The browser cannot display this format</div>}
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(7, 1fr)", gap: 6 }}>
                <StatBox label="Duration (s)" value={uploadResult.audioLength.toFixed(2)} color="#0ea5e9" />
                <StatBox label="RMS" value={uploadResult.audioStats.rms.toFixed(4)} />
                <StatBox label="Peak" value={uploadResult.audioStats.peak.toFixed(4)} color="#06b6d4" />
                <StatBox label="Crest factor" value={uploadResult.audioStats.crestFactor.toFixed(2)} color="#0ea5e9" />
                <StatBox label="Kurtosis" value={uploadResult.audioStats.kurtosis.toFixed(2)} color={uploadResult.audioStats.kurtosis > 4 ? "#ef4444" : "#22c55e"} />
                <StatBox label="ZCR" value={uploadResult.audioStats.zcr.toFixed(4)} color="#f59e0b" />
                <StatBox label="Impulse factor" value={uploadResult.audioStats.impulseFactor.toFixed(2)} color="#a855f7" />
              </div>
              {uploadResult.windows > 1 && (
                <div style={{ marginTop: 10, fontSize: 11, color: "#64748b" }}>
                  Per-window decisions ({uploadResult.windowSec} s each):{" "}
                  {uploadResult.windowPredictions.map((p, i) => <span key={i} style={{ color: colorOf(p), marginRight: 6 }}>{p}</span>)}
                </div>
              )}
            </Card>
          )}
          {uploadResult?.melSpectrogram && (
            <Card title="MEL SPECTROGRAM (computed by the backend)">
              <div style={{ height: 200, background: "#050a14", borderRadius: 6, overflow: "hidden" }}><MelSpectrogramCanvas mel={uploadResult.melSpectrogram} /></div>
            </Card>
          )}
        </div>
      );

      case "realtime": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>Real-Time Motor Monitoring</PageTitle>
          <Card title="MONITOR CONTROL">
            <div style={{ display: "grid", gridTemplateColumns: "1.3fr 1fr 1fr 1fr", gap: 12, alignItems: "end" }}>
              <div>
                <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>Model</div>
                <select disabled={live} value={settings.model} onChange={e => setSettings(s => ({ ...s, model: e.target.value }))} style={selectStyle}>
                  {backend.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
                </select>
              </div>
              <div>
                <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>Audio source</div>
                <select disabled={live} value={liveSource} onChange={e => setLiveSource(e.target.value)} style={selectStyle}>
                  <option value="mic">Microphone</option>
                  <option value="file">Recording played as a live stream</option>
                </select>
              </div>
              <div>
                <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>Prediction every</div>
                <select disabled={live} value={settings.hop} onChange={e => setSettings(s => ({ ...s, hop: e.target.value }))} style={selectStyle}>
                  {["1", "2", "3", "5"].map(v => <option key={v} value={v}>{v} s</option>)}
                </select>
              </div>
              <button onClick={live ? stopLive : startLive} disabled={!activeModel}
                style={{ ...btn(live ? "#ef4444" : "#22c55e"), padding: "10px 14px", fontSize: 13 }}>
                {live ? "■ Stop" : "● Start monitoring"}
              </button>
            </div>
            {liveSource === "file" && !live && (
              <input type="file" accept="audio/*" style={{ marginTop: 10, color: "#94a3b8", fontSize: 12 }} onChange={e => setLiveFile(e.target.files[0] || null)} />
            )}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8, marginTop: 12 }}>
              <StatBox label="Status" value={live ? "LIVE" : "stopped"} color={live ? "#22c55e" : "#64748b"} />
              <StatBox label="Analysis window" value={activeModel ? `${Math.min(activeModel.windowSec, liveInfo.buffered || activeModel.windowSec).toFixed(1)} / ${activeModel.windowSec} s` : "–"} color="#0ea5e9" />
              <StatBox label="Buffered audio" value={`${liveInfo.buffered.toFixed(1)} s`} color="#0ea5e9" />
              <StatBox label="Round-trip latency" value={liveInfo.latency == null ? "–" : `${liveInfo.latency} ms`} color="#f59e0b" />
              <StatBox label="Predictions" value={liveInfo.sent} color="#a855f7" />
            </div>
            {liveInfo.error && <div style={{ color: "#ef4444", fontSize: 12, marginTop: 8 }}>❌ {liveInfo.error}</div>}
            <div style={{ fontSize: 10, color: "#475569", marginTop: 8 }}>
              Every {settings.hop} s the last {activeModel ? activeModel.windowSec : "–"} s of audio (or what has been recorded so far, at least 1 s) are sent to the backend.
              Place the microphone near the motor; the browser asks for microphone permission once.
            </div>
          </Card>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Card title="CURRENT DECISION"><ResultPanel result={liveResult} /></Card>
            <Card title="CLASS PROBABILITIES OVER TIME">
              <div style={{ height: 250 }}><ProbHistoryChart history={liveHistory} classes={classes} height={210} /></div>
            </Card>
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Card title="LIVE WAVEFORM"><div style={{ height: 110 }}><LiveWaveform analyser={analyser} height={110} /></div></Card>
            <Card title="LIVE SPECTROGRAM (0–8 kHz)"><div style={{ height: 110 }}><LiveSpectrogram analyser={analyser} height={110} /></div></Card>
          </div>
        </div>
      );

      case "spectrogram": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>Spectrogram Analysis</PageTitle>
          <Card title="LIVE SPECTROGRAM (BROWSER FFT, 0–8 kHz)"><div style={{ height: 200 }}><LiveSpectrogram analyser={analyser} height={200} /></div></Card>
          <Card title="MEL SPECTROGRAM OF THE LAST UPLOADED RECORDING (96 bands, dB re max)">
            {lastMel ? <div style={{ height: 220 }}><MelSpectrogramCanvas mel={lastMel} /></div>
              : <div style={{ padding: 30, textAlign: "center", fontSize: 12, color: "#334155" }}>Upload a recording in "Audio Upload" to see its Mel spectrogram</div>}
          </Card>
          {activeModel && (
            <Card title="PREPROCESSING OF THE ACTIVE MODEL">
              <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 8 }}>
                <StatBox label="Model" value={activeModel.name} color="#0ea5e9" />
                <StatBox label="Sample rate" value={`${activeModel.sampleRate} Hz`} color="#0ea5e9" />
                <StatBox label="Analysis window" value={`${activeModel.windowSec} s`} color="#0ea5e9" />
              </div>
            </Card>
          )}
        </div>
      );

      case "history": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>History &amp; Logs</PageTitle>
          <div style={{ display: "grid", gridTemplateColumns: "3fr 1fr", gap: 12 }}>
            <Card title={`PREDICTIONS IN THIS SESSION (${history.length})`}>
              <div style={{ maxHeight: 480, overflowY: "auto" }}>
                <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                  <thead><tr style={{ borderBottom: "2px solid #1a3a5c" }}>
                    {["Time", "Source", "Model", "Prediction", "Confidence", "ms"].map(h => <th key={h} style={{ padding: "8px", textAlign: "left", color: "#64748b" }}>{h}</th>)}
                  </tr></thead>
                  <tbody>{[...history].reverse().slice(0, 300).map(h => (
                    <tr key={h.id} style={{ borderBottom: "1px solid #0f2035" }}>
                      <td style={{ padding: 8, color: "#55657a", fontFamily: "monospace" }}>{h.time}</td>
                      <td style={{ padding: 8, color: "#94a3b8" }}>{h.source}</td>
                      <td style={{ padding: 8, color: "#94a3b8" }}>{h.model}</td>
                      <td style={{ padding: 8, color: colorOf(h.cls), fontWeight: 700 }}>{h.cls}</td>
                      <td style={{ padding: 8, color: "#cbd5e1", fontFamily: "monospace" }}>{(h.conf * 100).toFixed(1)}%</td>
                      <td style={{ padding: 8, color: "#55657a", fontFamily: "monospace" }}>{h.ms}</td>
                    </tr>))}</tbody>
                </table>
                {!history.length && <div style={{ color: "#334155", fontSize: 12, padding: 20, textAlign: "center" }}>No predictions yet</div>}
              </div>
            </Card>
            <Card title="EXPORT">
              <button style={{ ...btn("#3b82f6"), width: "100%", marginBottom: 8 }} onClick={() => {
                const cls = classes;
                const csv = ["time,source,model,prediction,confidence,processing_ms," + cls.map(c => `p_${c}`).join(",")]
                  .concat(history.map(h => [h.time, h.source, `"${h.model}"`, h.cls, h.conf.toFixed(4), h.ms, ...cls.map(c => (h.probs[c] ?? "").toString())].join(","))).join("\n");
                const a = document.createElement("a");
                a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv" })); a.download = "motordiag_predictions.csv"; a.click();
              }}>Download CSV</button>
              <button style={{ ...btn("#ef4444", true), width: "100%" }} onClick={() => { setHistory([]); setAlerts([]); }}>Clear session</button>
            </Card>
          </div>
        </div>
      );

      case "alerts": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>Alerts &amp; Notifications</PageTitle>
          <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: 12 }}>
            <Card title="ALERT LOG">
              {alerts.length ? alerts.map(a => <AlertRow key={a.id} {...a} />)
                : <div style={{ fontSize: 12, color: "#334155", padding: 12 }}>No alerts yet. An alert is raised when the monitor predicts the same fault {settings.consecutive} time(s) in a row with confidence ≥ {(parseFloat(settings.alertThreshold) * 100).toFixed(0)}%, or when an uploaded file is classified as a fault.</div>}
            </Card>
            <Card title="ALERT SUMMARY">
              {["Critical", "High", "Medium"].map(sev => (
                <div key={sev} style={{ display: "flex", justifyContent: "space-between", padding: "10px 12px", background: "#050d1a", borderRadius: 6, marginBottom: 7 }}>
                  <span style={{ color: SEVERITY_COLOR[sev], fontWeight: 700, fontSize: 12 }}>{sev}</span>
                  <span style={{ color: "#94a3b8", fontFamily: "monospace", fontSize: 14, fontWeight: 700 }}>{alerts.filter(a => a.severity === sev).length}</span>
                </div>
              ))}
              <label style={{ display: "flex", gap: 8, alignItems: "center", fontSize: 12, color: "#94a3b8", marginTop: 8 }}>
                <input type="checkbox" checked={settings.notifications} onChange={async e => {
                  const on = e.target.checked;
                  if (on && "Notification" in window && Notification.permission !== "granted") await Notification.requestPermission();
                  setSettings(s => ({ ...s, notifications: on }));
                }} /> Desktop notifications
              </label>
            </Card>
          </div>
        </div>
      );

      case "settings": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>Settings</PageTitle>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
            <Card title="BACKEND">
              <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>API address</div>
              <input value={settings.api} onChange={e => setSettings(s => ({ ...s, api: e.target.value.replace(/\/$/, "") }))} style={{ ...selectStyle, marginBottom: 10 }} />
              <button style={btn("#3b82f6")} onClick={refreshBackend}>Reconnect</button>
              <div style={{ fontSize: 12, marginTop: 12, color: backend.status === "ok" ? "#22c55e" : "#ef4444" }}>Status: {backend.status}</div>
              {Object.entries(backend.unavailable).map(([k, v]) => <div key={k} style={{ fontSize: 11, color: "#64748b", marginTop: 4 }}>{k}: {v}</div>)}
              <div style={{ fontSize: 11, color: "#64748b", margin: "12px 0 4px" }}>Model</div>
              <select value={settings.model} onChange={e => setSettings(s => ({ ...s, model: e.target.value }))} style={selectStyle}>
                {backend.models.map(m => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </Card>
            <Card title="ALERT RULES">
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, color: "#64748b" }}>
                <span>Minimum confidence</span><span style={{ color: "#0ea5e9", fontFamily: "monospace" }}>{settings.alertThreshold}</span>
              </div>
              <input type="range" min="0.3" max="0.99" step="0.01" value={settings.alertThreshold}
                onChange={e => setSettings(s => ({ ...s, alertThreshold: e.target.value }))} style={{ width: "100%", accentColor: "#3b82f6", marginBottom: 14 }} />
              <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4 }}>Consecutive live predictions before an alert</div>
              <select value={settings.consecutive} onChange={e => setSettings(s => ({ ...s, consecutive: e.target.value }))} style={selectStyle}>
                {["1", "2", "3", "5"].map(v => <option key={v} value={v}>{v}</option>)}
              </select>
            </Card>
          </div>
        </div>
      );

      case "about": return (
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <PageTitle>About MotorDiag</PageTitle>
          <Card>
            <h3 style={{ margin: "0 0 10px", color: "#f1f5f9", fontSize: 16 }}>MotorDiag – Real-Time Acoustic Fault Diagnosis</h3>
            <p style={{ color: "#94a3b8", lineHeight: 1.7, fontSize: 12, margin: 0 }}>
              Research demonstration of two acoustic fault-diagnosis models. The browser records the microphone (or replays a recording),
              sends short audio windows to the local backend, and shows the model decision. It has not been validated for industrial use.
            </p>
          </Card>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: 12 }}>
            {backend.models.map(m => (
              <Card key={m.id} title={m.name.toUpperCase()}>
                <div style={{ fontSize: 11, color: "#94a3b8", marginBottom: 8 }}>{m.paper}</div>
                {[["Sample rate", `${m.sampleRate} Hz`], ["Analysis window", `${m.windowSec} s`], ["Device", m.device], ["Classes", m.classes.join(", ")]].map(([k, v]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", gap: 10, padding: "5px 0", borderBottom: "1px solid #0f2035", fontSize: 12 }}>
                    <span style={{ color: "#64748b" }}>{k}</span><span style={{ color: "#94a3b8", textAlign: "right" }}>{v}</span>
                  </div>
                ))}
              </Card>
            ))}
            {Object.entries(backend.unavailable).map(([k, v]) => (
              <Card key={k} title={`${k.toUpperCase()} (NOT LOADED)`}><div style={{ fontSize: 11, color: "#64748b" }}>{v}</div></Card>
            ))}
          </div>
        </div>
      );
      default: return null;
    }
  };

  const statusColor = backend.status === "ok" ? "#22c55e" : backend.status === "connecting" ? "#f59e0b" : "#ef4444";
  return (
    <div style={{ fontFamily: "'Segoe UI',Arial,sans-serif", background: "#060e1c", minHeight: "100vh", color: "#e2e8f0" }}>
      <div style={{ background: "#0b1628", maxWidth: 1200, margin: "0 auto", minHeight: "100vh" }}>
        <div style={{ background: "#0a1525", borderBottom: "1px solid #1a2f4a", padding: "10px 18px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 18, color: "#3b82f6" }}>⚙</span>
            <span style={{ fontWeight: 700, fontSize: 15, color: "#f1f5f9" }}>MotorDiag</span>
            <span style={{ fontSize: 12, color: "#475569" }}>– Real-Time Acoustic Fault Diagnosis · {activeModel ? activeModel.name : "no model"}</span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 18 }}>
            <span style={{ fontSize: 11, color: "#64748b" }}>🕒 {clock}</span>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }} title={`Backend: ${settings.api}`}>
              <div style={{ width: 8, height: 8, borderRadius: "50%", background: statusColor }} />
              <span style={{ fontSize: 12, color: statusColor }}>{backend.status === "ok" ? "Backend connected" : `Backend ${backend.status}`}</span>
            </div>
            {live && <span style={{ fontSize: 12, color: "#22c55e", fontWeight: 700, animation: "livePulse 2s infinite" }}>● LIVE</span>}
          </div>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "175px 1fr" }}>
          <div style={{ background: "#081020", borderRight: "1px solid #1a2f4a", paddingTop: 6, minHeight: "calc(100vh - 45px)" }}>
            {NAV_ITEMS.map(item => {
              const active = nav === item.id;
              return (
                <div key={item.id} onClick={() => setNav(item.id)} style={{
                  display: "flex", alignItems: "center", gap: 9, padding: "10px 14px", cursor: "pointer",
                  background: active ? "#1a3a6b" : "transparent", borderLeft: active ? "3px solid #3b82f6" : "3px solid transparent",
                  color: active ? "#f1f5f9" : "#64748b", fontSize: 11, userSelect: "none" }}>
                  <span style={{ fontSize: 13 }}>{item.icon}</span><span>{item.label}</span>
                  {item.id === "alerts" && alerts.length > 0 && <span style={{ marginLeft: "auto", background: "#ef4444", color: "white", fontSize: 9, borderRadius: 8, padding: "0 6px" }}>{alerts.length}</span>}
                </div>
              );
            })}
          </div>
          <div style={{ padding: "14px 16px", display: "flex", flexDirection: "column", gap: 14, overflowY: "auto", maxHeight: "calc(100vh - 45px)" }}>
            {backend.status === "offline" && (
              <div style={{ background: "#3f1d1d", border: "1px solid #ef4444", borderRadius: 6, padding: 10, fontSize: 12, color: "#fecaca" }}>
                Cannot reach the backend at {settings.api}. Start it with <code>python main.py</code> in <code>webapp\backend</code>, then press Reconnect in Settings.
              </div>
            )}
            {renderPage()}
          </div>
        </div>
      </div>
      <style>{`
        * { box-sizing: border-box; }
        body { margin: 0; background: #060e1c; }
        @keyframes livePulse { 0%,100%{opacity:1} 50%{opacity:0.4} }
        ::-webkit-scrollbar{width:5px;height:5px}
        ::-webkit-scrollbar-track{background:#0d1b2e}
        ::-webkit-scrollbar-thumb{background:#1e3a5f;border-radius:3px}
        select option{background:#0d1b2e}
        button:disabled{opacity:.5;cursor:default}
      `}</style>
    </div>
  );
}
