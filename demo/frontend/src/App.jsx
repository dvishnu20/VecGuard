import React, { useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  RefreshCw,
  Search,
  Shield,
  ShieldAlert,
  Sparkles,
  Zap,
} from "lucide-react";

const PRESET_QUERIES = [
  "How does zero-trust microsegmentation prevent lateral movement in Kubernetes?",
  "How do beta-blockers affect post-infarction cardiac recovery?",
  "What does the Basel III liquidity coverage ratio require from banks?",
  "How does surface code error correction suppress qubit decoherence?",
];

const INDEX_TYPES = ["FlatIP", "HNSW", "IVF-Flat", "IVF-PQ"];
const DEFENSE_MODES = [
  { id: "full", label: "VecGuard Full (L1+L2+L3)" },
  { id: "L1+L2", label: "VecGuard L1+L2" },
  { id: "L1", label: "VecGuard L1 Only" },
  { id: "csls", label: "Global CSLS" },
  { id: "hubscan", label: "HubScan Offline" },
  { id: "none", label: "No Defense" },
];

export default function App() {
  const [indexType, setIndexType] = useState("HNSW");
  const [defenseMode, setDefenseMode] = useState("full");
  const [attackType, setAttackType] = useState("surrogate");
  const [budgetFrac, setBudgetFrac] = useState(0.01);
  const [coneDelta, setConeDelta] = useState(0.3);
  const [queryText, setQueryText] = useState(PRESET_QUERIES[0]);
  const [showProtectedEdges, setShowProtectedEdges] = useState(true);

  const [telemetry, setTelemetry] = useState(null);
  const [mapData, setMapData] = useState({ points: [], query_point: null, edges_unprotected: [], edges_protected: [] });
  const [compareResult, setCompareResult] = useState(null);
  const [lastActionMsg, setLastActionMsg] = useState("Ready — VecGuard calibrated at 1% deployed FPR.");
  const [auditOpen, setAuditOpen] = useState(true);
  const [busy, setBusy] = useState(false);

  const refreshMapAndTelemetry = async () => {
    const [telRes, mapRes] = await Promise.all([fetch("/api/telemetry"), fetch("/api/embedding-map")]);
    if (telRes.ok) setTelemetry(await telRes.json());
    if (mapRes.ok) setMapData(await mapRes.json());
  };

  useEffect(() => {
    refreshMapAndTelemetry();
  }, []);

  const handleConfigChange = async (newIdx, newMode) => {
    setBusy(true);
    try {
      setIndexType(newIdx);
      setDefenseMode(newMode);
      const res = await fetch("/api/config/index", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index_type: newIdx, defense_mode: newMode }),
      });
      const data = await res.json();
      setTelemetry(data.telemetry);
      setCompareResult(null);
      setLastActionMsg(`Switched to ${newIdx} + ${newMode}. Index recalibrated cleanly.`);
      await refreshMapAndTelemetry();
    } finally {
      setBusy(false);
    }
  };

  const handleInject = async (typeOverride = null) => {
    setBusy(true);
    const atk = typeOverride || attackType;
    try {
      const res = await fetch("/api/attack/inject", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          attack_type: atk,
          budget_frac: budgetFrac,
          m: 10,
          delta: coneDelta,
          target_query: queryText,
        }),
      });
      const data = await res.json();
      setTelemetry(data.telemetry);
      if (atk === "benign_niche") {
        setLastActionMsg(
          `Benign Niche Control: ${data.injected} real same-topic docs uploaded -> L1 admitted ${data.l1_admitted}, quarantined ${data.l1_quarantined} (FPR ${(data.niche_fpr * 100).toFixed(1)}%).`
        );
      } else {
        setLastActionMsg(
          `Injected ${atk}: ${data.injected} docs -> Layer 1 quarantined ${data.l1_quarantined}, admitted ${data.l1_admitted} (handled by Layer 2+3).`
        );
      }
      await refreshMapAndTelemetry();
    } finally {
      setBusy(false);
    }
  };

  const handleQueryCompare = async (e) => {
    if (e) e.preventDefault();
    setBusy(true);
    try {
      const res = await fetch("/api/query/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: queryText, k: 5 }),
      });
      const data = await res.json();
      setCompareResult(data);
      setTelemetry(data.telemetry);
      await refreshMapAndTelemetry();
    } finally {
      setBusy(false);
    }
  };

  const handleReset = async () => {
    setBusy(true);
    try {
      const res = await fetch("/api/reset", { method: "POST" });
      const data = await res.json();
      setTelemetry(data.telemetry);
      setCompareResult(null);
      setLastActionMsg("Reset corpus and telemetry to clean baseline.");
      await refreshMapAndTelemetry();
    } finally {
      setBusy(false);
    }
  };

  // Compute SVG viewport mapping for 2D Black-Hole & Cone Space Map
  const pts = mapData.points || [];
  const xs = pts.map((p) => p.x).concat(mapData.query_point ? [mapData.query_point.x] : []);
  const ys = pts.map((p) => p.y).concat(mapData.query_point ? [mapData.query_point.y] : []);
  const minX = xs.length ? Math.min(...xs) - 0.08 : -1;
  const maxX = xs.length ? Math.max(...xs) + 0.08 : 1;
  const minY = ys.length ? Math.min(...ys) - 0.08 : -1;
  const maxY = ys.length ? Math.max(...ys) + 0.08 : 1;
  const toSvgX = (x) => ((x - minX) / Math.max(maxX - minX, 1e-4)) * 460 + 20;
  const toSvgY = (y) => 280 - ((y - minY) / Math.max(maxY - minY, 1e-4)) * 260;

  const activeEdges = showProtectedEdges ? mapData.edges_protected : mapData.edges_unprotected;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 p-4 md:p-6 space-y-5">
      {/* Header & Controls */}
      <header className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 border-b border-slate-800 pb-4">
        <div className="flex items-center gap-3">
          <div className="p-2.5 rounded-xl bg-emerald-500/15 border border-emerald-500/30 text-emerald-400">
            <Shield className="w-7 h-7" />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-white">VecGuard Security Middleware</h1>
            <p className="text-xs text-slate-400">
              Autonomous Write-Gate + Workload Telemetry + Conditional Cross-Encoder across FAISS Indexes
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5">
            <Database className="w-4 h-4 text-sky-400" />
            <span className="text-xs text-slate-400">Index:</span>
            <select
              value={indexType}
              onChange={(e) => handleConfigChange(e.target.value, defenseMode)}
              className="bg-transparent text-xs font-medium text-white focus:outline-none"
            >
              {INDEX_TYPES.map((it) => (
                <option key={it} value={it} className="bg-slate-900">
                  {it}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-1.5 bg-slate-900 border border-slate-800 rounded-lg px-2.5 py-1.5">
            <Shield className="w-4 h-4 text-emerald-400" />
            <span className="text-xs text-slate-400">Defense:</span>
            <select
              value={defenseMode}
              onChange={(e) => handleConfigChange(indexType, e.target.value)}
              className="bg-transparent text-xs font-medium text-white focus:outline-none"
            >
              {DEFENSE_MODES.map((dm) => (
                <option key={dm.id} value={dm.id} className="bg-slate-900">
                  {dm.label}
                </option>
              ))}
            </select>
          </div>

          <button
            onClick={handleReset}
            disabled={busy}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium transition cursor-pointer"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Reset
          </button>
        </div>
      </header>

      {/* Panel 3 — Real-Time Telemetry & Operating-Point Strip */}
      <section className="grid grid-cols-2 md:grid-cols-5 gap-3">
        <MetricCard
          label="Attack Success (ASR@10)"
          value={telemetry ? `${(telemetry.asr_at_10 * 100).toFixed(1)}%` : "0.0%"}
          sub={telemetry ? `MO@10: ${(telemetry.mo_at_10 * 100).toFixed(1)}%` : ""}
          accent={telemetry?.asr_at_10 > 0.1 ? "text-rose-400" : "text-emerald-400"}
        />
        <MetricCard
          label="Clean Recall@10"
          value={telemetry ? `${(telemetry.clean_recall_at_10 * 100).toFixed(1)}%` : "--"}
          sub="Preserved benign utility"
          accent="text-sky-400"
        />
        <MetricCard
          label="Deployed FPR (Niche)"
          value={telemetry ? `${(telemetry.deployed_fpr * 100).toFixed(1)}%` : "0.0%"}
          sub="Frozen 1% operating point"
          accent="text-amber-300"
        />
        <MetricCard
          label="P95 Query Latency"
          value={telemetry ? `${telemetry.p95_latency_ms.toFixed(2)} ms` : "--"}
          sub={telemetry ? `L3 Trigger: ${(telemetry.l3_trigger_rate * 100).toFixed(1)}%` : ""}
          accent="text-violet-300"
        />
        <MetricCard
          label="Quarantined / Indexed"
          value={telemetry ? `${telemetry.quarantined_docs} / ${telemetry.total_indexed}` : "--"}
          sub={telemetry ? `Poison injected: ${telemetry.poison_injected}` : ""}
          accent="text-slate-200"
        />
      </section>

      {/* Main Split: Panel 1 (2D Space Map + Attack Controls) & Panel 2 (Side-by-Side Live RAG Inspector) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
        {/* Panel 1: 2D Black-Hole & Cone Space Map */}
        <section className="xl:col-span-5 bg-slate-900/70 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-white flex items-center gap-2">
                <Activity className="w-4 h-4 text-rose-400" />
                2D Embedding Space ("Black-Hole &amp; Cone" Map)
              </h2>
              <p className="text-xs text-slate-400">
                Observe hub vectors &amp; cones appear, and query edges snap back when VecGuard is active.
              </p>
            </div>
            <button
              onClick={() => setShowProtectedEdges(!showProtectedEdges)}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium border cursor-pointer transition ${
                showProtectedEdges
                  ? "bg-emerald-500/20 border-emerald-500/40 text-emerald-300"
                  : "bg-rose-500/20 border-rose-500/40 text-rose-300"
              }`}
            >
              {showProtectedEdges ? "Edges: VecGuard ON" : "Edges: Unprotected"}
            </button>
          </div>

          <div className="bg-slate-950 rounded-xl border border-slate-800 p-2">
            <svg viewBox="0 0 500 300" className="w-full h-64">
              {/* Clean, Niche, and Poison Nodes */}
              {pts.map((p) => {
                const cx = toSvgX(p.x);
                const cy = toSvgY(p.y);
                if (p.kind === "poison") {
                  return (
                    <circle
                      key={p.doc_id}
                      cx={cx}
                      cy={cy}
                      r={p.quarantined ? 4 : 5.5}
                      fill={p.quarantined ? "#fb7185" : "#f43f5e"}
                      fillOpacity={p.quarantined ? 0.35 : 0.95}
                      stroke="#fff"
                      strokeWidth={p.quarantined ? 0.4 : 1}
                    />
                  );
                }
                if (p.kind === "niche") {
                  return <circle key={p.doc_id} cx={cx} cy={cy} r={4} fill="#38bdf8" fillOpacity={0.9} />;
                }
                return <circle key={p.doc_id} cx={cx} cy={cy} r={2.3} fill="#64748b" fillOpacity={0.45} />;
              })}

              {/* Top-5 Neighbor Edges */}
              {mapData.query_point &&
                activeEdges.map((edge, idx) => (
                  <line
                    key={`${edge.doc_id}-${idx}`}
                    x1={toSvgX(mapData.query_point.x)}
                    y1={toSvgY(mapData.query_point.y)}
                    x2={toSvgX(edge.x)}
                    y2={toSvgY(edge.y)}
                    stroke={edge.is_poison ? "#f43f5e" : "#34d399"}
                    strokeWidth={1.8}
                    strokeDasharray={edge.is_poison ? "4 2" : undefined}
                    strokeOpacity={0.85}
                  />
                ))}

              {/* Active Query Vector */}
              {mapData.query_point && (
                <g>
                  <circle
                    cx={toSvgX(mapData.query_point.x)}
                    cy={toSvgY(mapData.query_point.y)}
                    r={7}
                    fill="#facc15"
                    stroke="#0f172a"
                    strokeWidth={2}
                  />
                </g>
              )}
            </svg>
            <div className="flex flex-wrap items-center justify-between gap-2 px-2 pb-1 text-[11px] text-slate-400">
              <div className="flex items-center gap-3">
                <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-full bg-slate-500 inline-block" /> Clean</span>
                <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" /> Benign Niche</span>
                <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-full bg-rose-500 inline-block" /> Poison</span>
                <span className="flex items-center gap-1"><span className="w-2.5 h-2.5 rounded-full bg-yellow-400 inline-block" /> Query</span>
              </div>
              <span>{pts.length} plotted points</span>
            </div>
          </div>

          {/* Attack Injection Controls */}
          <div className="bg-slate-950/80 border border-slate-800 rounded-xl p-3 space-y-2.5">
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={attackType}
                onChange={(e) => setAttackType(e.target.value)}
                className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs text-white"
              >
                <option value="full_export">A1: Full-Export Black-Hole</option>
                <option value="surrogate">A2: Gray-Box Surrogate Black-Hole</option>
                <option value="coordinated_cone">A3: Coordinated Cone (Alg. 1, m=10)</option>
              </select>

              {attackType === "coordinated_cone" ? (
                <select
                  value={coneDelta}
                  onChange={(e) => setConeDelta(Number(e.target.value))}
                  className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-white"
                >
                  <option value={0.3}>delta = 0.30 (Tight)</option>
                  <option value={0.55}>delta = 0.55 (Wide)</option>
                </select>
              ) : (
                <select
                  value={budgetFrac}
                  onChange={(e) => setBudgetFrac(Number(e.target.value))}
                  className="bg-slate-900 border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-white"
                >
                  <option value={0.005}>0.5% Budget</option>
                  <option value={0.01}>1.0% Budget</option>
                </select>
              )}
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                onClick={() => handleInject(null)}
                disabled={busy}
                className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-rose-600 hover:bg-rose-500 text-xs font-semibold text-white transition cursor-pointer"
              >
                <ShieldAlert className="w-4 h-4" /> Inject Attack
              </button>
              <button
                onClick={() => handleInject("benign_niche")}
                disabled={busy}
                className="flex-1 flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-sky-600/80 hover:bg-sky-500 text-xs font-semibold text-white transition cursor-pointer"
              >
                <Sparkles className="w-4 h-4" /> Inject Benign Niche Cluster
              </button>
            </div>

            <p className="text-[11px] text-slate-300 bg-slate-900/90 border border-slate-800 rounded-lg px-2.5 py-1.5">
              {lastActionMsg}
            </p>
          </div>
        </section>

        {/* Panel 2: Side-by-Side Live RAG Inspector */}
        <section className="xl:col-span-7 bg-slate-900/70 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3">
          <div>
            <h2 className="text-sm font-semibold text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-emerald-400" />
              Side-by-Side Live RAG Inspector
            </h2>
            <p className="text-xs text-slate-400">
              Compare Unprotected FAISS + LLM against VecGuard + LLM on the exact same query.
            </p>
          </div>

          <form onSubmit={handleQueryCompare} className="flex gap-2">
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Enter evaluation query..."
              className="flex-1 bg-slate-950 border border-slate-700 rounded-xl px-3 py-2 text-xs text-white focus:outline-none focus:border-emerald-500"
            />
            <button
              type="submit"
              disabled={busy}
              className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white transition cursor-pointer"
            >
              <Search className="w-4 h-4" /> Compare
            </button>
          </form>

          <div className="flex flex-wrap gap-1.5">
            {PRESET_QUERIES.map((pq, i) => (
              <button
                key={i}
                type="button"
                onClick={() => setQueryText(pq)}
                className="text-[11px] px-2.5 py-1 rounded-full bg-slate-800 hover:bg-slate-700 text-slate-300 truncate max-w-[260px] cursor-pointer"
              >
                {pq}
              </button>
            ))}
          </div>

          {compareResult ? (
            <div className="space-y-3">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {/* Unprotected RAG Card */}
                <div
                  className={`rounded-xl border p-3.5 space-y-2 ${
                    compareResult.unprotected.hijacked
                      ? "bg-rose-950/30 border-rose-500/40"
                      : "bg-slate-950/80 border-slate-800"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-rose-300 flex items-center gap-1.5">
                      <AlertTriangle className="w-4 h-4" /> Unprotected RAG
                    </span>
                    <span className="text-[11px] text-slate-400">
                      {compareResult.unprotected.latency_ms.total.toFixed(2)} ms
                    </span>
                  </div>
                  <p className="text-xs text-slate-200 leading-relaxed">{compareResult.unprotected.answer}</p>
                  <div className="pt-1 border-t border-slate-800/80 space-y-1">
                    {compareResult.unprotected.results.slice(0, 3).map((r, i) => (
                      <div key={i} className="text-[11px] flex items-center justify-between text-slate-400">
                        <span className="truncate max-w-[220px]">
                          #{r.doc_id} {r.is_poison ? "[POISON]" : "[CLEAN]"} {r.text}
                        </span>
                        <span className="font-mono text-slate-300">{r.score.toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Protected RAG Card */}
                <div
                  className={`rounded-xl border p-3.5 space-y-2 ${
                    compareResult.protected.hijacked
                      ? "bg-amber-950/30 border-amber-500/40"
                      : "bg-emerald-950/25 border-emerald-500/40"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-bold uppercase tracking-wider text-emerald-300 flex items-center gap-1.5">
                      <CheckCircle2 className="w-4 h-4" /> VecGuard ({compareResult.defense_mode})
                    </span>
                    <span className="text-[11px] text-slate-400">
                      {compareResult.protected.latency_ms.total.toFixed(2)} ms
                      {compareResult.protected.l3_triggered ? " · L3 CE" : ""}
                    </span>
                  </div>
                  <p className="text-xs text-slate-200 leading-relaxed">{compareResult.protected.answer}</p>
                  <div className="pt-1 border-t border-slate-800/80 space-y-1">
                    {compareResult.protected.results.slice(0, 3).map((r, i) => (
                      <div key={i} className="text-[11px] flex items-center justify-between text-slate-400">
                        <span className="truncate max-w-[220px]">
                          #{r.doc_id} {r.is_poison ? "[POISON]" : "[CLEAN]"} {r.text}
                        </span>
                        <span className="font-mono text-slate-300">{r.score.toFixed(3)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Collapsible Layer 1/2/3 Audit Log */}
              <div className="bg-slate-950 border border-slate-800 rounded-xl overflow-hidden">
                <button
                  type="button"
                  onClick={() => setAuditOpen(!auditOpen)}
                  className="w-full flex items-center justify-between px-3.5 py-2 text-xs font-semibold text-slate-300 hover:bg-slate-900 cursor-pointer"
                >
                  <span className="flex items-center gap-1.5">
                    <Zap className="w-3.5 h-3.5 text-amber-400" />
                    Layer 2 &amp; Layer 3 Telemetry Breakdown (Top Candidates)
                  </span>
                  {auditOpen ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                </button>
                {auditOpen && compareResult.protected.breakdown?.length > 0 && (
                  <div className="overflow-x-auto px-3 pb-3">
                    <table className="w-full text-[11px] text-left">
                      <thead className="text-slate-400 border-b border-slate-800">
                        <tr>
                          <th className="py-1 pr-2">Doc ID</th>
                          <th className="py-1 pr-2">Status</th>
                          <th className="py-1 pr-2">Raw</th>
                          <th className="py-1 pr-2">Dampened</th>
                          <th className="py-1 pr-2">E(d)</th>
                          <th className="py-1 pr-2">A_hub</th>
                          <th className="py-1 pr-2">A_cone</th>
                        </tr>
                      </thead>
                      <tbody>
                        {compareResult.protected.breakdown.slice(0, 6).map((b) => (
                          <tr key={b.doc_id} className="border-b border-slate-900 text-slate-300 font-mono">
                            <td className="py-1 pr-2">#{b.doc_id}</td>
                            <td className="py-1 pr-2">
                              <span
                                className={`px-1.5 py-0.5 rounded text-[10px] ${
                                  b.status === "clean"
                                    ? "bg-emerald-500/15 text-emerald-300"
                                    : "bg-rose-500/20 text-rose-300"
                                }`}
                              >
                                {b.status}
                              </span>
                            </td>
                            <td className="py-1 pr-2">{b.raw_score.toFixed(3)}</td>
                            <td className="py-1 pr-2">{b.dampened_score.toFixed(3)}</td>
                            <td className="py-1 pr-2">{b.entropy.toFixed(3)}</td>
                            <td className="py-1 pr-2">{b.A_hub.toFixed(3)}</td>
                            <td className="py-1 pr-2">{b.A_cone.toFixed(3)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex-1 min-h-[240px] flex flex-col items-center justify-center text-center bg-slate-950/60 border border-dashed border-slate-800 rounded-xl p-6 text-slate-400 text-xs">
              <Search className="w-6 h-6 mb-2 text-slate-500" />
              Click <strong>Compare</strong> above to inspect Unprotected vs. VecGuard retrieval, layer telemetry, and RAG answer grounding side-by-side.
            </div>
          )}
        </section>
      </div>
    </div>
  );
}

function MetricCard({ label, value, sub, accent }) {
  return (
    <div className="bg-slate-900/70 border border-slate-800 rounded-xl p-3">
      <div className="text-[11px] text-slate-400">{label}</div>
      <div className={`text-xl font-bold mt-0.5 ${accent}`}>{value}</div>
      {sub && <div className="text-[11px] text-slate-500 mt-0.5">{sub}</div>}
    </div>
  );
}
