"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator
from sqlalchemy import select
from starlette.concurrency import run_in_threadpool

from atlas.agent.graph import AgentDeps, build_graph
from atlas.api import routes_admin, routes_chat
from atlas.api.security import hash_password
from atlas.api.state import AppState, get_state, set_state
from atlas.config import get_settings
from atlas.db.models import User
from atlas.db.session import init_db, sessionmaker
from atlas.ingestion.pipeline import IngestionPipeline
from atlas.llm.client import get_llm
from atlas.log_setup import setup_logging
from atlas.models.encoders import get_encoders
from atlas.retrieval.cache import SemanticCache
from atlas.retrieval.retriever import Retriever
from atlas.retrieval.store import VectorStore

log = logging.getLogger("atlas")

DEMO_USERS = [
    # email, name, groups, admin
    ("evan@northwind.example", "Evan (new hire)", ["everyone"], False),
    ("alice@northwind.example", "Alice (engineer)", ["engineering"], False),
    ("harry@northwind.example", "Harry (HR)", ["hr"], False),
    ("lena@northwind.example", "Lena (VP, admin)", ["leadership", "engineering", "hr"], True),
]
DEMO_PASSWORD = "atlas-demo"


async def seed_demo_users() -> None:
    async with sessionmaker()() as session:
        if (await session.execute(select(User).limit(1))).scalar_one_or_none():
            return
        for email, name, groups, is_admin in DEMO_USERS:
            session.add(User(email=email, name=name, groups=groups, is_admin=is_admin,
                             password_hash=hash_password(DEMO_PASSWORD)))
        await session.commit()
        log.info("seeded demo users")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s.log_level)
    await init_db()
    await seed_demo_users()

    encoders = get_encoders()
    t0 = time.perf_counter()
    await run_in_threadpool(encoders.warmup)
    log.info("models warm", extra={"extra": {"seconds": round(time.perf_counter() - t0, 1)}})

    store = VectorStore(s)
    llm = get_llm()
    pipeline = IngestionPipeline(store, encoders, llm, s)
    await pipeline.setup()
    retriever = Retriever(store, encoders, s)
    cache = SemanticCache(store.client, s)
    deps = AgentDeps(retriever=retriever, llm=llm, encoders=encoders, cache=cache, settings=s)
    set_state(AppState(store=store, encoders=encoders, llm=llm, retriever=retriever,
                       cache=cache, pipeline=pipeline, graph=build_graph(deps), deps=deps))
    log.info("ready", extra={"extra": {"llm": s.llm_provider if llm.available else "none",
                                       "model": s.llm_model}})
    yield
    await store.client.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Atlas", version="0.1.0", lifespan=lifespan,
                  description="Permission-aware multimodal enterprise knowledge copilot")
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173",
                                                      "http://localhost:3000"],
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def request_timing(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        return response

    app.include_router(routes_admin.auth)
    app.include_router(routes_chat.router)
    app.include_router(routes_admin.admin)

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    async def readyz() -> dict:
        st = get_state()
        return {"status": "ready", "chunks_indexed": await st.store.count(),
                "llm": st.llm.available}

    Instrumentator().instrument(app).expose(app, endpoint="/metrics", include_in_schema=False)
    return app


app = create_app()
