"""Chat (JSON + SSE streaming), retrieval-only search, image search, assets, feedback."""

from __future__ import annotations

import json
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse

from atlas.api.security import Principal, current_user, rate_limited
from atlas.api.state import get_state
from atlas.config import get_settings
from atlas.db.models import Document, Feedback, QueryLog
from atlas.db.session import get_session, sessionmaker
from atlas.llm.client import Usage

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None


class ChatResponse(BaseModel):
    query_id: str
    session_id: str
    answer: str
    citations: list[dict[str, Any]]
    answered: bool
    cache_hit: bool
    grounding: float | None
    route: str
    latency_ms: float
    trace: list[dict[str, Any]]


async def _history(session: AsyncSession, user_id: str, session_id: str) -> list[dict]:
    """Conversation memory is server-side (clients cannot inject fake assistant turns)."""
    rows = (await session.execute(
        select(QueryLog).where(QueryLog.user_id == user_id, QueryLog.session_id == session_id)
        .order_by(QueryLog.created_at.desc()).limit(3))).scalars().all()
    hist: list[dict] = []
    for r in reversed(rows):
        hist += [{"role": "user", "content": r.question},
                 {"role": "assistant", "content": r.answer}]
    return hist


def _initial_state(req: ChatRequest, user: Principal, history: list[dict]) -> dict:
    return {"question": req.question.strip(), "history": history, "groups": user.groups,
            "trace": [], "flags": []}


async def _log(user: Principal, session_id: str, state: dict, latency_ms: float,
               query_id: str) -> None:
    usage: Usage = state.get("usage") or Usage()
    async with sessionmaker()() as session:
        session.add(QueryLog(
            id=query_id, user_id=user.id, session_id=session_id, question=state["question"],
            standalone_query=state.get("standalone_query"), answer=state.get("answer", ""),
            route=state.get("route", "retrieve"), answered=bool(state.get("answered")),
            cache_hit=bool(state.get("cache_hit")), citations=state.get("citations", []),
            trace={"nodes": state.get("trace", []), "flags": state.get("flags", [])},
            grounding=state.get("grounding"), latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens,
            llm_calls=usage.calls))
        await session.commit()


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, user: Principal = Depends(rate_limited),
               session: AsyncSession = Depends(get_session)) -> ChatResponse:
    sid = req.session_id or uuid.uuid4().hex
    state0 = _initial_state(req, user, await _history(session, user.id, sid))
    t0 = time.perf_counter()
    state = await get_state().graph.ainvoke(state0)
    latency = round((time.perf_counter() - t0) * 1000, 1)
    qid = str(uuid.uuid4())
    await _log(user, sid, state, latency, qid)
    return ChatResponse(
        query_id=qid, session_id=sid, answer=state.get("answer", ""),
        citations=state.get("citations", []), answered=bool(state.get("answered")),
        cache_hit=bool(state.get("cache_hit")), grounding=state.get("grounding"),
        route=state.get("route", "retrieve"), latency_ms=latency,
        trace=state.get("trace", []))


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest, user: Principal = Depends(rate_limited),
                      session: AsyncSession = Depends(get_session)) -> EventSourceResponse:
    """Server-Sent Events: status -> citations -> token* -> done.
    Sources arrive before the first token, so the UI can render them immediately."""
    sid = req.session_id or uuid.uuid4().hex
    state0 = _initial_state(req, user, await _history(session, user.id, sid))
    qid = str(uuid.uuid4())

    async def events():
        t0 = time.perf_counter()
        first_token_ms = None
        final: dict[str, Any] = dict(state0)
        try:
            async for mode, payload in get_state().graph.astream(
                    state0, stream_mode=["custom", "updates"]):
                if mode == "custom":
                    if payload.get("type") == "token" and first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - t0) * 1000, 1)
                    yield {"event": payload["type"], "data": json.dumps(payload)}
                else:  # merge node updates into the final state
                    for upd in payload.values():
                        for k, v in (upd or {}).items():
                            if k in ("trace", "flags"):
                                final[k] = final.get(k, []) + v
                            else:
                                final[k] = v
        except Exception as e:
            yield {"event": "error", "data": json.dumps({"message": str(e)[:300]})}
            return
        latency = round((time.perf_counter() - t0) * 1000, 1)
        final.setdefault("trace", []).append({"node": "ttft", "ms": first_token_ms})
        await _log(user, sid, final, latency, qid)
        yield {"event": "done", "data": json.dumps({
            "query_id": qid, "session_id": sid, "answer": final.get("answer", ""),
            "citations": final.get("citations", []), "answered": bool(final.get("answered")),
            "cache_hit": bool(final.get("cache_hit")), "grounding": final.get("grounding"),
            "route": final.get("route"), "latency_ms": latency,
            "first_token_ms": first_token_ms, "trace": final.get("trace", [])})}

    return EventSourceResponse(events())


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=8, ge=1, le=30)


@router.post("/search")
async def search(req: SearchRequest, user: Principal = Depends(rate_limited)) -> dict:
    """Retrieval only (no LLM): used by the UI's search tab, the MCP server and the evals."""
    res = await get_state().retriever.retrieve([req.query], user.groups, top_k=req.top_k)
    return {"results": [c.model_dump() | {"image_url": f"/api/assets/{c.image_path}"
                                          if c.image_path else None} for c in res.chunks],
            "timings_ms": res.timings_ms}


@router.post("/search/image")
async def search_by_image(file: UploadFile = File(...), top_k: int = Form(8),
                          user: Principal = Depends(rate_limited)) -> dict:
    """Reverse image search: 'where is this screenshot/diagram from?'"""
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(400, "Upload an image")
    data = await file.read()
    if len(data) > 8 * 1024 * 1024:
        raise HTTPException(413, "Image too large (8 MB max)")
    st = get_state()
    with tempfile.NamedTemporaryFile(suffix=Path(file.filename or "x.png").suffix,
                                     delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        vec = await st.encoders.aembed_image_file(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    hits = await st.store.image_search(vec, user.groups, limit=top_k)
    return {"results": [c.model_dump() | {"image_url": f"/api/assets/{c.image_path}"}
                        for c in hits]}


@router.get("/assets/{doc_id}/{name}")
async def asset(doc_id: str, name: str, user: Principal = Depends(current_user),
                session: AsyncSession = Depends(get_session)) -> FileResponse:
    """Images are served through an ACL check too: no leaking diagrams via direct URL."""
    doc = await session.get(Document, doc_id)
    if not doc or not set(doc.allowed_groups) & set(user.groups):
        raise HTTPException(404, "Not found")
    root = Path(get_settings().assets_dir).resolve()
    path = (root / doc_id / name).resolve()
    if root not in path.parents or not path.exists():  # path traversal guard
        raise HTTPException(404, "Not found")
    return FileResponse(path)


class FeedbackRequest(BaseModel):
    query_id: str
    rating: int = Field(ge=-1, le=1)
    comment: str | None = Field(default=None, max_length=2000)


@router.post("/feedback")
async def feedback(req: FeedbackRequest, user: Principal = Depends(current_user),
                   session: AsyncSession = Depends(get_session)) -> dict:
    log = await session.get(QueryLog, req.query_id)
    if not log or log.user_id != user.id:
        raise HTTPException(404, "Query not found")
    session.add(Feedback(query_id=req.query_id, user_id=user.id, rating=req.rating,
                         comment=req.comment))
    await session.commit()
    return {"ok": True}
