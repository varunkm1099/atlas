"""MCP server: lets Claude Desktop / Claude Code / Cursor / any MCP agent use Atlas as a tool.

It is a thin client of the Atlas HTTP API, authenticated as a real user, so every
call goes through the same ACL filter, rate limiter and audit log as the web UI.
Agents get no back door into documents.

    ATLAS_URL=http://localhost:8000 ATLAS_EMAIL=alice@northwind.example \
    ATLAS_PASSWORD=atlas-demo  python -m atlas.mcp_server

Claude Desktop config (claude_desktop_config.json):
    {"mcpServers": {"atlas": {"command": "uv", "args": ["run", "--directory",
     "<repo>/backend", "python", "-m", "atlas.mcp_server"],
     "env": {"ATLAS_EMAIL": "...", "ATLAS_PASSWORD": "..."}}}}
"""

from __future__ import annotations

import os

import httpx
from mcp.server.mcpserver import MCPServer

API = os.environ.get("ATLAS_URL", "http://localhost:8000")
server = MCPServer(
    name="atlas",
    instructions="Search and ask questions over the company's internal documents "
                 "(policies, runbooks, architecture, product specs). Results respect the "
                 "signed-in user's permissions. Always cite the returned sources.",
)
_token: str | None = None


async def _client() -> httpx.AsyncClient:
    global _token
    if _token is None:
        async with httpx.AsyncClient(base_url=API, timeout=30) as c:
            r = await c.post("/api/auth/login", json={
                "email": os.environ["ATLAS_EMAIL"], "password": os.environ["ATLAS_PASSWORD"]})
            r.raise_for_status()
            _token = r.json()["access_token"]
    return httpx.AsyncClient(base_url=API, timeout=120,
                             headers={"Authorization": f"Bearer {_token}"})


@server.tool(description="Hybrid semantic + keyword search over company documents, "
                         "including text found inside diagrams and screenshots. Returns "
                         "ranked passages with their source paths. No LLM is involved.")
async def search_knowledge(query: str, top_k: int = 6) -> list[dict]:
    async with await _client() as c:
        r = await c.post("/api/search", json={"query": query, "top_k": top_k})
        r.raise_for_status()
    return [{"source": x["source"], "title": x["title"], "type": x["modality"],
             "page": x["page"], "score": x["rerank_score"], "text": x["text"][:1500]}
            for x in r.json()["results"]]


@server.tool(description="Ask Atlas a question. It answers only from company documents "
                         "with numbered citations, or says it could not find the answer.")
async def ask_atlas(question: str) -> dict:
    async with await _client() as c:
        r = await c.post("/api/chat", json={"question": question})
        r.raise_for_status()
    d = r.json()
    return {"answer": d["answer"], "answered": d["answered"],
            "sources": [{"n": x["index"], "source": x["source"], "title": x["title"]}
                        for x in d["citations"]]}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
