"""Background ingestion worker backed by a Postgres job queue.

Why not Celery/Redis? ``SELECT ... FOR UPDATE SKIP LOCKED`` gives us a durable,
transactional, horizontally-scalable queue with zero extra infrastructure. Several
workers can run in parallel; each job is claimed by exactly one. Failed jobs are
retried with a capped attempt count (poison-message protection).

Usage:
    python -m atlas.ingestion.worker            # run forever
    python -m atlas.ingestion.worker --sync     # enqueue changed files, process, exit
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from atlas.config import get_settings
from atlas.db.models import Document, IngestionJob
from atlas.db.session import init_db, sessionmaker
from atlas.ingestion.pipeline import IngestionPipeline
from atlas.log_setup import setup_logging
from atlas.retrieval.store import VectorStore

log = logging.getLogger("atlas.worker")
MAX_ATTEMPTS = 3


async def enqueue_sync(session: AsyncSession, pipeline: IngestionPipeline) -> int:
    to_upsert, to_delete = await pipeline.plan_sync(session)
    # don't enqueue duplicates of jobs that are already pending
    pending = set((await session.execute(
        select(IngestionJob.path).where(IngestionJob.status.in_(["queued", "running"]))
    )).scalars())
    n = 0
    for p in to_upsert:
        if p not in pending:
            session.add(IngestionJob(path=p, action="upsert"))
            n += 1
    for p in to_delete:
        if p not in pending:
            session.add(IngestionJob(path=p, action="delete"))
            n += 1
    await session.commit()
    log.info("sync planned", extra={"extra": {"upsert": len(to_upsert),
                                              "delete": len(to_delete), "enqueued": n}})
    return n


async def claim_job(session: AsyncSession) -> IngestionJob | None:
    stmt = (
        select(IngestionJob)
        .where(IngestionJob.status == "queued")
        .order_by(IngestionJob.created_at)
        .limit(1)
    )
    if session.bind and session.bind.dialect.name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)
    job = (await session.execute(stmt)).scalar_one_or_none()
    if job:
        job.status, job.attempts = "running", job.attempts + 1
        await session.commit()
    return job


async def process_one(pipeline: IngestionPipeline) -> bool:
    Session = sessionmaker()
    async with Session() as session:
        job = await claim_job(session)
        if not job:
            return False
        job_id, path, action, groups = job.id, job.path, job.action, job.allowed_groups
    async with Session() as session:
        try:
            if action == "delete":
                stats = await pipeline.delete_file(session, path)
            else:
                stats = await pipeline.ingest_file(session, path, groups=groups)
            await session.execute(update(IngestionJob).where(IngestionJob.id == job_id)
                                  .values(status="done", result=stats.__dict__, error=None))
        except Exception as e:
            log.exception("job failed", extra={"extra": {"path": path}})
            await session.rollback()
            job = await session.get(IngestionJob, job_id)
            assert job is not None
            job.status = "failed" if job.attempts >= MAX_ATTEMPTS else "queued"
            job.error = f"{type(e).__name__}: {e}"[:2000]
        await session.commit()
    return True


async def run(sync: bool, once: bool, reindex: bool = False) -> None:
    s = get_settings()
    setup_logging(s.log_level)
    await init_db()
    pipeline = IngestionPipeline(VectorStore())
    await pipeline.setup()
    if reindex:  # e.g. after changing the chunker or embedding model
        async with sessionmaker()() as session:
            await session.execute(update(Document).values(content_hash=""))
            await session.commit()
    if sync or reindex:
        async with sessionmaker()() as session:
            await enqueue_sync(session, pipeline)
    idle = 0
    while True:
        did = await process_one(pipeline)
        if did:
            idle = 0
            continue
        if once:
            break
        idle = min(idle + 1, 10)
        await asyncio.sleep(0.5 * idle)  # back-off while idle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sync", action="store_true", help="scan corpus and enqueue changes")
    ap.add_argument("--once", action="store_true", help="exit when the queue is empty")
    ap.add_argument("--reindex", action="store_true", help="re-embed every document")
    ap.add_argument("--watch", action="store_true",
                    help="keep consuming the queue after --sync (the Docker worker mode)")
    a = ap.parse_args()
    once = a.once or ((a.sync or a.reindex) and not a.watch)
    asyncio.run(run(sync=a.sync, once=once, reindex=a.reindex))


if __name__ == "__main__":
    main()
