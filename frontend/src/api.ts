export type User = { email: string; name: string; groups: string[]; is_admin: boolean };

export type Citation = {
  index: number;
  chunk_id: string;
  doc_id: string;
  title: string;
  source: string;
  snippet: string;
  modality: "text" | "table" | "image";
  page: number | null;
  image_url: string | null;
  score: number | null;
};

export type TraceNode = { node: string; ms: number | null; [k: string]: unknown };

export type Done = {
  query_id: string;
  session_id: string;
  answer: string;
  citations: Citation[];
  answered: boolean;
  cache_hit: boolean;
  grounding: number | null;
  route: string;
  latency_ms: number;
  first_token_ms: number | null;
  trace: TraceNode[];
};

let token: string | null = localStorage.getItem("atlas_token");

export const auth = {
  get token() {
    return token;
  },
  set(t: string | null) {
    token = t;
    if (t) localStorage.setItem("atlas_token", t);
    else localStorage.removeItem("atlas_token");
  },
};

/** Asset URLs need the token as a query param because <img> cannot send headers. */
export const assetUrl = (u: string | null) => (u ? `${u}?token=${token}` : "");

export async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");
  const r = await fetch(path, { ...init, headers });
  if (r.status === 401) {
    auth.set(null);
    location.reload();
  }
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? r.statusText);
  return r.json();
}

export type StreamHandlers = {
  onStatus?: (node: string, data: Record<string, unknown>) => void;
  onCitations?: (c: Citation[]) => void;
  onToken?: (t: string) => void;
  onReplace?: (t: string) => void;
  onDone?: (d: Done) => void;
  onError?: (m: string) => void;
};

/** POST + Server-Sent Events (EventSource only supports GET, so we parse the stream). */
export async function streamChat(question: string, sessionId: string | null, h: StreamHandlers) {
  const r = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: JSON.stringify({ question, session_id: sessionId }),
  });
  if (!r.ok || !r.body) {
    h.onError?.((await r.json().catch(() => ({}))).detail ?? r.statusText);
    return;
  }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value.replace(/\r\n/g, "\n");
    let i;
    while ((i = buf.indexOf("\n\n")) >= 0) {
      const raw = buf.slice(0, i);
      buf = buf.slice(i + 2);
      let event = "message";
      let data = "";
      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (!data) continue;
      const p = JSON.parse(data);
      if (event === "status") h.onStatus?.(p.node, p);
      else if (event === "citations") h.onCitations?.(p.citations);
      else if (event === "token") h.onToken?.(p.text);
      else if (event === "replace") h.onReplace?.(p.text);
      else if (event === "done") h.onDone?.(p);
      else if (event === "error") h.onError?.(p.message);
    }
  }
}
