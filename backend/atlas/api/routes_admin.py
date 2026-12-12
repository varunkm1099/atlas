"""Auth endpoints + admin console: documents, ingestion jobs, analytics, knowledge gaps."""

from __future__ import annotations

import statistics
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from atlas.api.security import (
    Principal,
    admin_user,
    create_token,
    current_user,
    verify_password,
)
from atlas.api.state import get_state
from atlas.config import get_settings
from atlas.db.models import Document, Feedback, IngestionJob, QueryLog, User
from atlas.db.session import get_session
from atlas.ingestion.loaders import SUPPORTED_EXTS
from atlas.ingestion.worker import enqueue_sync

auth = APIRouter(prefix="/api/auth", tags=["auth"])
admin = APIRouter(prefix="/api/admin", tags=["admin"])


class LoginRequest(BaseModel):
    email: str
    password: str


@auth.post("/login")
async def login(req: LoginRequest, session: AsyncSession = Depends(get_session)) -> dict:
    user = (await session.execute(select(User).where(User.email == req.email.lower()))
            ).scalar_one_or_none()
    if not user or not verify_password(req.password, user.password_hash):
        raise HTTPException(401, "Invalid credentials")
    return {"access_token": create_token(user), "token_type": "bearer",
            "user": {"email": user.email, "name": user.name, "groups": user.groups,
                     "is_admin": user.is_admin}}


@auth.get("/me")
async def me(user: Principal = Depends(current_user)) -> Principal:
    return user


# ---------------------------------------------------------------- documents --
@admin.get("/documents")
async def documents(_: Principal = Depends(admin_user),
                    session: AsyncSession = Depends(get_session)) -> list[dict]:
    rows = (await session.execute(select(Document).order_by(Document.source))).scalars()
    return [{"id": d.id, "source": d.source, "title": d.title, "mime": d.mime,
             "groups": d.allowed_groups, "chunks": d.chunk_count, "images": d.image_count,
             "status": d.status, "updated_at": d.updated_at} for d in rows]


@admin.post("/sync")
async def sync(_: Principal = Depends(admin_user),
               session: AsyncSession = Depends(get_session)) -> dict:
    """Diff the corpus against the registry and enqueue only what changed."""
    n = await enqueue_sync(session, get_state().pipeline)
    return {"enqueued": n}


@admin.post("/upload")
async def upload(file: UploadFile = File(...), folder: str = Form("uploads"),
                 groups: str = Form("everyone"), _: Principal = Depends(admin_user),
                 session: AsyncSession = Depends(get_session)) -> dict:
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED_EXTS:
        raise HTTPException(400, f"Unsupported type. Allowed: {sorted(SUPPORTED_EXTS)}")
    folder = "/".join(p for p in folder.replace("\\", "/").split("/") if p not in ("", "..", "."))
    root = Path(get_settings().data_dir) / "corpus"
    dest = root / folder / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(await file.read())
    rel = dest.relative_to(root).as_posix()
    job = IngestionJob(path=rel, action="upsert",
                       allowed_groups=[g.strip() for g in groups.split(",") if g.strip()])
    session.add(job)
    await session.commit()
    return {"job_id": job.id, "path": rel}


@admin.get("/jobs")
async def jobs(_: Principal = Depends(admin_user),
               session: AsyncSession = Depends(get_session)) -> list[dict]:
    rows = (await session.execute(select(IngestionJob).order_by(
        IngestionJob.created_at.desc()).limit(50))).scalars()
    return [{"id": j.id, "path": j.path, "action": j.action, "status": j.status,
             "attempts": j.attempts, "error": j.error, "result": j.result,
             "created_at": j.created_at} for j in rows]


# ---------------------------------------------------------------- analytics --
def _pct(values: list[float], p: float) -> float | None:
    if not values:
        return None
    return round(float(np.percentile(values, p)), 1)


@admin.get("/stats")
async def stats(days: int = 14, _: Principal = Depends(admin_user),
                session: AsyncSession = Depends(get_session)) -> dict:
    since = datetime.now(UTC) - timedelta(days=days)
    logs = (await session.execute(select(QueryLog).where(QueryLog.created_at >= since))
            ).scalars().all()
    fb = (await session.execute(select(Feedback.rating, func.count()).group_by(Feedback.rating)
                                )).all()
    retrieval = [q for q in logs if q.route in ("retrieve", "refuse")]
    lat = [q.latency_ms for q in logs if not q.cache_hit]
    by_day: dict[str, int] = {}
    for q in logs:
        d = q.created_at.date().isoformat()
        by_day[d] = by_day.get(d, 0) + 1
    grounding = [q.grounding for q in logs if q.grounding is not None]
    return {
        "queries": len(logs),
        "answer_rate": round(sum(q.answered for q in retrieval) / len(retrieval), 3)
        if retrieval else None,
        "cache_hit_rate": round(sum(q.cache_hit for q in logs) / len(logs), 3) if logs else None,
        "latency_ms": {"p50": _pct(lat, 50), "p95": _pct(lat, 95)},
        "avg_grounding": round(statistics.mean(grounding), 3) if grounding else None,
        "tokens": {"prompt": sum(q.prompt_tokens for q in logs),
                   "completion": sum(q.completion_tokens for q in logs)},
        "llm_calls": sum(q.llm_calls for q in logs),
        "feedback": {("up" if r > 0 else "down"): n for r, n in fb},
        "per_day": dict(sorted(by_day.items())),
        "blocked": sum(1 for q in logs if q.route == "blocked"),
    }


@admin.get("/queries")
async def queries(limit: int = 50, _: Principal = Depends(admin_user),
                  session: AsyncSession = Depends(get_session)) -> list[dict]:
    rows = (await session.execute(select(QueryLog, User.email).join(
        User, User.id == QueryLog.user_id, isouter=True).order_by(
        QueryLog.created_at.desc()).limit(limit))).all()
    return [{"id": q.id, "user": email, "question": q.question, "answer": q.answer[:500],
             "route": q.route, "answered": q.answered, "cache_hit": q.cache_hit,
             "grounding": q.grounding, "latency_ms": q.latency_ms, "trace": q.trace,
             "citations": [c.get("source") for c in q.citations], "created_at": q.created_at}
            for q, email in rows]


@admin.get("/gaps")
async def knowledge_gaps(days: int = 30, threshold: float = 0.72,
                         _: Principal = Depends(admin_user),
                         session: AsyncSession = Depends(get_session)) -> list[dict]:
    """Cluster questions we could not answer (or got thumbs-down) -> what docs to write next.

    Greedy centroid clustering on normalised embeddings: O(n*k), no extra dependency,
    and good enough for the hundreds of gap questions a team produces per month.
    """
    since = datetime.now(UTC) - timedelta(days=days)
    unanswered = (await session.execute(select(QueryLog.question).where(
        QueryLog.created_at >= since, QueryLog.route == "refuse"))).scalars().all()
    downvoted = (await session.execute(select(QueryLog.question).join(
        Feedback, Feedback.query_id == QueryLog.id).where(
        Feedback.rating < 0, QueryLog.created_at >= since))).scalars().all()
    items = [(q, "unanswered") for q in unanswered] + [(q, "downvoted") for q in downvoted]
    if not items:
        return []
    enc = get_state().encoders
    vecs = np.asarray(await run_in_threadpool(enc.embed_dense, [q for q, _ in items]))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12

    clusters: list[dict] = []
    for (q, kind), v in zip(items, vecs, strict=True):
        best, best_sim = None, threshold
        for c in clusters:
            sim = float(v @ (c["centroid"] / np.linalg.norm(c["centroid"])))
            if sim >= best_sim:
                best, best_sim = c, sim
        if best is None:
            clusters.append({"centroid": v.copy(), "members": [(q, kind, v)]})
        else:
            best["centroid"] += v
            best["members"].append((q, kind, v))

    out = []
    for c in clusters:
        cen = c["centroid"] / np.linalg.norm(c["centroid"])
        rep = max(c["members"], key=lambda m: float(m[2] @ cen))[0]
        out.append({"topic": rep, "count": len(c["members"]),
                    "unanswered": sum(1 for m in c["members"] if m[1] == "unanswered"),
                    "downvoted": sum(1 for m in c["members"] if m[1] == "downvoted"),
                    "examples": list(dict.fromkeys(m[0] for m in c["members"]))[:5]})
    return sorted(out, key=lambda x: x["count"], reverse=True)
