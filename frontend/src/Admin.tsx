import { useEffect, useState } from "react";
import { api } from "./api";

type Stats = {
  queries: number;
  answer_rate: number | null;
  cache_hit_rate: number | null;
  latency_ms: { p50: number | null; p95: number | null };
  avg_grounding: number | null;
  tokens: { prompt: number; completion: number };
  llm_calls: number;
  feedback: Record<string, number>;
  per_day: Record<string, number>;
  blocked: number;
};
type Gap = { topic: string; count: number; unanswered: number; downvoted: number; examples: string[] };
type Doc = { id: string; source: string; title: string; mime: string; groups: string[]; chunks: number; images: number; updated_at: string };
type Q = { id: string; user: string; question: string; route: string; answered: boolean; cache_hit: boolean; grounding: number | null; latency_ms: number; created_at: string };
type Job = { id: string; path: string; action: string; status: string; attempts: number; error: string | null };

const pct = (v: number | null) => (v == null ? "–" : `${Math.round(v * 100)}%`);
const ms = (v: number | null) => (v == null ? "–" : v > 1000 ? `${(v / 1000).toFixed(2)}s` : `${Math.round(v)}ms`);

export default function Admin() {
  const [stats, setStats] = useState<Stats | null>(null);
  const [gaps, setGaps] = useState<Gap[]>([]);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [queries, setQueries] = useState<Q[]>([]);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [msg, setMsg] = useState("");

  const load = async () => {
    const [s, g, d, q, j] = await Promise.all([
      api<Stats>("/api/admin/stats"),
      api<Gap[]>("/api/admin/gaps"),
      api<Doc[]>("/api/admin/documents"),
      api<Q[]>("/api/admin/queries?limit=25"),
      api<Job[]>("/api/admin/jobs"),
    ]);
    setStats(s); setGaps(g); setDocs(d); setQueries(q); setJobs(j);
  };
  useEffect(() => { load(); }, []);

  const sync = async () => {
    const r = await api<{ enqueued: number }>("/api/admin/sync", { method: "POST" });
    setMsg(`Sync enqueued ${r.enqueued} changed file(s); the worker will index them.`);
    load();
  };
  const upload = async (f: File | undefined, groups: string) => {
    if (!f) return;
    const fd = new FormData();
    fd.append("file", f);
    fd.append("groups", groups);
    const r = await api<{ path: string }>("/api/admin/upload", { method: "POST", body: fd });
    setMsg(`Uploaded ${r.path}; queued for ingestion.`);
    load();
  };
  const [groups, setGroups] = useState("everyone");
  const maxDay = Math.max(1, ...Object.values(stats?.per_day ?? {}));

  return (
    <div className="admin">
      <div className="kpis">
        <Kpi label="Questions (14d)" value={String(stats?.queries ?? "–")} />
        <Kpi label="Answer rate" value={pct(stats?.answer_rate ?? null)} />
        <Kpi label="Citation coverage" value={pct(stats?.avg_grounding ?? null)} />
        <Kpi label="Cache hit rate" value={pct(stats?.cache_hit_rate ?? null)} />
        <Kpi label="Latency p50 / p95" value={`${ms(stats?.latency_ms.p50 ?? null)} / ${ms(stats?.latency_ms.p95 ?? null)}`} />
        <Kpi label="LLM tokens" value={((stats?.tokens.prompt ?? 0) + (stats?.tokens.completion ?? 0)).toLocaleString()} />
        <Kpi label="Feedback 👍 / 👎" value={`${stats?.feedback.up ?? 0} / ${stats?.feedback.down ?? 0}`} />
        <Kpi label="Blocked (guardrails)" value={String(stats?.blocked ?? 0)} />
      </div>

      <div className="grid2">
        <section className="card">
          <h3>Knowledge gaps</h3>
          <p className="muted small">Questions Atlas could not answer (or got 👎), grouped by meaning. This is the list of docs to write next.</p>
          {gaps.length === 0 && <p className="muted">No gaps yet 🎉</p>}
          {gaps.map((g) => (
            <div key={g.topic} className="gap-row">
              <span className="count">{g.count}</span>
              <div>
                <b>{g.topic}</b>
                <div className="muted small">{g.unanswered} unanswered · {g.downvoted} downvoted</div>
                {g.examples.length > 1 && <div className="muted small">e.g. {g.examples.slice(1, 3).join(" · ")}</div>}
              </div>
            </div>
          ))}
        </section>
        <section className="card">
          <h3>Questions per day</h3>
          <div className="bars">
            {Object.entries(stats?.per_day ?? {}).map(([d, n]) => (
              <div key={d} className="bar" title={`${d}: ${n}`}>
                <div style={{ height: `${(n / maxDay) * 100}%` }} />
                <span>{d.slice(5)}</span>
              </div>
            ))}
          </div>
          <h3>Ingestion</h3>
          <div className="row">
            <button onClick={sync}>Sync corpus</button>
            <input value={groups} onChange={(e) => setGroups(e.target.value)} placeholder="groups, comma-separated" />
            <label className="ghost upload">Upload document<input type="file" hidden onChange={(e) => upload(e.target.files?.[0], groups)} /></label>
          </div>
          {msg && <p className="muted small">{msg}</p>}
          <table>
            <tbody>
              {jobs.slice(0, 6).map((j) => (
                <tr key={j.id}><td className={`status ${j.status}`}>{j.status}</td><td>{j.action}</td><td>{j.path}</td><td className="error small">{j.error?.slice(0, 60)}</td></tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>

      <section className="card">
        <h3>Recent questions</h3>
        <table>
          <thead><tr><th>User</th><th>Question</th><th>Route</th><th>Cited</th><th>Latency</th></tr></thead>
          <tbody>
            {queries.map((q) => (
              <tr key={q.id}>
                <td className="muted">{q.user?.split("@")[0]}</td>
                <td>{q.question}</td>
                <td><span className={`pill ${q.route === "refuse" ? "amber" : q.route === "blocked" ? "red" : q.cache_hit ? "green" : ""}`}>{q.cache_hit ? "cache" : q.route}</span></td>
                <td>{pct(q.grounding)}</td>
                <td>{ms(q.latency_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="card">
        <h3>Indexed documents ({docs.length})</h3>
        <table>
          <thead><tr><th>Source</th><th>Type</th><th>Access</th><th>Chunks</th><th>Images</th></tr></thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.id}><td>{d.source}</td><td className="muted">{d.mime.split("/").pop()?.slice(0, 12)}</td><td>{d.groups.map((g) => <span key={g} className="pill">{g}</span>)}</td><td>{d.chunks}</td><td>{d.images}</td></tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="card kpi">
      <div className="muted small">{label}</div>
      <div className="kpi-v">{value}</div>
    </div>
  );
}
