import { useState } from "react";
import { api, assetUrl } from "./api";

type Hit = {
  chunk_id: string;
  title: string;
  source: string;
  text: string;
  modality: string;
  page: number | null;
  image_url: string | null;
  rerank_score: number | null;
  fusion_score: number;
};

export default function Search() {
  const [q, setQ] = useState("");
  const [hits, setHits] = useState<Hit[]>([]);
  const [info, setInfo] = useState("");
  const [busy, setBusy] = useState(false);

  const textSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    const t0 = performance.now();
    const r = await api<{ results: Hit[]; timings_ms: Record<string, number> }>("/api/search", {
      method: "POST",
      body: JSON.stringify({ query: q, top_k: 10 }),
    });
    setHits(r.results);
    setInfo(`${r.results.length} results in ${Math.round(performance.now() - t0)} ms · ` +
      Object.entries(r.timings_ms).map(([k, v]) => `${k} ${Math.round(v)}ms`).join(" · "));
    setBusy(false);
  };

  const imageSearch = async (f: File | undefined) => {
    if (!f) return;
    setBusy(true);
    const fd = new FormData();
    fd.append("file", f);
    const r = await api<{ results: Hit[] }>("/api/search/image", { method: "POST", body: fd });
    setHits(r.results);
    setInfo(`Visually similar images to "${f.name}" (CLIP image→image)`);
    setBusy(false);
  };

  return (
    <div className="search">
      <form onSubmit={textSearch} className="composer static">
        <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search text, tables and inside images…" />
        <button disabled={busy || !q.trim()}>Search</button>
        <label className="ghost upload">
          🖼 Search by image
          <input type="file" accept="image/*" hidden onChange={(e) => imageSearch(e.target.files?.[0])} />
        </label>
      </form>
      {info && <p className="muted small">{info}</p>}
      <div className="hits">
        {hits.map((h) => (
          <div key={h.chunk_id} className="card hit">
            <div className="src-head">
              <span className={`badge ${h.modality}`}>{h.modality}</span>
              <b>{h.title}</b>
              {h.page && <span className="muted"> · p.{h.page}</span>}
              <span className="grow" />
              <span className="muted small">
                {h.rerank_score != null ? `rerank ${h.rerank_score.toFixed(2)}` : `sim ${h.fusion_score.toFixed(3)}`}
              </span>
            </div>
            <div className="muted small">{h.source}</div>
            {h.image_url && <img src={assetUrl(h.image_url)} alt={h.title} />}
            <div className="snippet">{h.text.slice(0, 400)}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
