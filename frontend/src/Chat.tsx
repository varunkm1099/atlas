import { Fragment, useRef, useState } from "react";
import { api, assetUrl, streamChat, type Citation, type Done } from "./api";

type Turn = {
  question: string;
  answer: string;
  citations: Citation[];
  steps: string[];
  done?: Done;
  error?: string;
  rated?: number;
};

const STEP_LABEL: Record<string, string> = {
  guard: "Checking request",
  cache_lookup: "Semantic cache",
  plan: "Planning query",
  retrieve: "Hybrid search + rerank",
  rewrite: "Rewriting query",
  generate: "Writing answer",
  verify: "Verifying citations",
};

const EXAMPLES = [
  "How do I connect to the VPN from home?",
  "Where is the robot charging bay in the Reno warehouse?",
  "Why did we choose Kafka, and which services publish to it?",
  "What is the salary band for a senior software engineer?",
  "What does error E117 mean?",
];

/** Tiny markdown: **bold**, `code`, bullets, and [n] citation chips. */
function Answer({ text, citations, onCite }: { text: string; citations: Citation[]; onCite: (n: number) => void }) {
  const known = new Set(citations.map((c) => c.index));
  const inline = (s: string, key: number) =>
    s.split(/(\[\d+\]|\*\*[^*]+\*\*|`[^`]+`)/g).map((p, i) => {
      const m = p.match(/^\[(\d+)\]$/);
      if (m) {
        const n = Number(m[1]);
        return known.has(n) || citations.length === 0 ? (
          <button key={`${key}-${i}`} className="cite" onClick={() => onCite(n)}>{n}</button>
        ) : null;
      }
      if (p.startsWith("**")) return <b key={`${key}-${i}`}>{p.slice(2, -2)}</b>;
      if (p.startsWith("`")) return <code key={`${key}-${i}`}>{p.slice(1, -1)}</code>;
      return <Fragment key={`${key}-${i}`}>{p}</Fragment>;
    });
  return (
    <div className="answer">
      {text.split("\n").map((line, i) => {
        const b = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)/);
        if (b) return <div key={i} className="bullet">• {inline(b[1], i)}</div>;
        if (!line.trim()) return <div key={i} className="gap" />;
        return <p key={i}>{inline(line, i)}</p>;
      })}
    </div>
  );
}

export default function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [focus, setFocus] = useState<string | null>(null);
  const [showTrace, setShowTrace] = useState<number | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  const update = (fn: (t: Turn) => Turn) =>
    setTurns((ts) => [...ts.slice(0, -1), fn(ts[ts.length - 1])]);

  const ask = async (question: string) => {
    if (!question.trim() || busy) return;
    setBusy(true);
    setQ("");
    setTurns((ts) => [...ts, { question, answer: "", citations: [], steps: [] }]);
    await streamChat(question, sessionId, {
      onStatus: (node) => update((t) => (t.steps.includes(node) ? t : { ...t, steps: [...t.steps, node] })),
      onCitations: (c) => update((t) => ({ ...t, citations: c })),
      onToken: (tok) => update((t) => ({ ...t, answer: t.answer + tok })),
      onReplace: (txt) => update((t) => ({ ...t, answer: txt })),
      onDone: (d) => {
        setSessionId(d.session_id);
        update((t) => ({ ...t, done: d, answer: d.answer, citations: d.citations }));
      },
      onError: (m) => update((t) => ({ ...t, error: m })),
    });
    setBusy(false);
    setTimeout(() => bottom.current?.scrollIntoView({ behavior: "smooth" }), 50);
  };

  const rate = async (i: number, rating: number) => {
    const d = turns[i].done;
    if (!d) return;
    await api("/api/feedback", { method: "POST", body: JSON.stringify({ query_id: d.query_id, rating }) });
    setTurns((ts) => ts.map((t, j) => (j === i ? { ...t, rated: rating } : t)));
  };

  return (
    <div className="chat">
      {turns.length === 0 && (
        <div className="empty">
          <h2>Ask anything about Northwind</h2>
          <p className="muted">Answers come only from documents you're allowed to see, with citations, including diagrams and screenshots.</p>
          <div className="examples">
            {EXAMPLES.map((e) => <button key={e} className="ghost" onClick={() => ask(e)}>{e}</button>)}
          </div>
        </div>
      )}
      {turns.map((t, i) => (
        <div key={i} className="turn">
          <div className="q">{t.question}</div>
          <div className="a card">
            {!t.done && !t.error && (
              <div className="steps">
                {t.steps.map((s) => <span key={s} className="step">{STEP_LABEL[s] ?? s}</span>)}
                <span className="spinner" />
              </div>
            )}
            {t.error ? <p className="error">{t.error}</p> : (
              <Answer text={t.answer} citations={t.citations} onCite={(n) => setFocus(`${i}-${n}`)} />
            )}
            {t.citations.length > 0 && (
              <div className="sources">
                {t.citations.map((c) => (
                  <div key={c.index} className={`source ${focus === `${i}-${c.index}` ? "focus" : ""}`}>
                    <div className="src-head">
                      <span className="cite">{c.index}</span>
                      <span className={`badge ${c.modality}`}>{c.modality}</span>
                      <b>{c.title}</b>
                      {c.page && <span className="muted"> · p.{c.page}</span>}
                    </div>
                    <div className="muted small">{c.source}</div>
                    {c.image_url ? (
                      <a href={assetUrl(c.image_url)} target="_blank" rel="noreferrer">
                        <img src={assetUrl(c.image_url)} alt={c.title} />
                      </a>
                    ) : (
                      <div className="snippet">{c.snippet.slice(0, 220)}…</div>
                    )}
                  </div>
                ))}
              </div>
            )}
            {t.done && (
              <div className="meta">
                <span>{(t.done.latency_ms / 1000).toFixed(2)}s</span>
                {t.done.first_token_ms != null && <span>first token {(t.done.first_token_ms / 1000).toFixed(2)}s</span>}
                {t.done.cache_hit && <span className="pill green">cache hit</span>}
                {t.done.grounding != null && <span className="pill">cited {Math.round(t.done.grounding * 100)}%</span>}
                {!t.done.answered && t.done.route === "refuse" && <span className="pill amber">knowledge gap logged</span>}
                {t.done.route === "blocked" && <span className="pill red">blocked by guardrail</span>}
                <button className="ghost" onClick={() => setShowTrace(showTrace === i ? null : i)}>trace</button>
                <span className="grow" />
                <button className={`ghost ${t.rated === 1 ? "on" : ""}`} onClick={() => rate(i, 1)}>👍</button>
                <button className={`ghost ${t.rated === -1 ? "on" : ""}`} onClick={() => rate(i, -1)}>👎</button>
              </div>
            )}
            {showTrace === i && t.done && (
              <pre className="trace">{t.done.trace.map((n) => `${n.node.padEnd(14)} ${String(n.ms ?? "").padStart(7)} ms  ${JSON.stringify(Object.fromEntries(Object.entries(n).filter(([k]) => k !== "node" && k !== "ms")))}`).join("\n")}</pre>
            )}
          </div>
        </div>
      ))}
      <div ref={bottom} />
      <form className="composer" onSubmit={(e) => { e.preventDefault(); ask(q); }}>
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask a question…" disabled={busy} />
        <button type="submit" disabled={busy || !q.trim()}>Ask</button>
        {sessionId && <button type="button" className="ghost" onClick={() => { setTurns([]); setSessionId(null); }}>New chat</button>}
      </form>
    </div>
  );
}
