"""Auth: bcrypt password hashes + short-lived HS256 JWTs carrying the user's groups."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession

from atlas.config import get_settings
from atlas.db.models import User
from atlas.db.session import get_session

bearer = HTTPBearer(auto_error=False)


class Principal(BaseModel):
    id: str
    email: str
    name: str
    groups: list[str]
    is_admin: bool


def hash_password(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def verify_password(pw: str, hashed: str) -> bool:
    return bcrypt.checkpw(pw.encode(), hashed.encode())


def create_token(user: User) -> str:
    s = get_settings()
    now = datetime.now(UTC)
    return jwt.encode(
        {"sub": user.id, "email": user.email, "iat": now,
         "exp": now + timedelta(minutes=s.jwt_ttl_minutes)},
        s.jwt_secret, algorithm="HS256")


async def _principal_from_token(token: str, session: AsyncSession) -> Principal:
    try:
        payload = jwt.decode(token, get_settings().jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError as e:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token") from e
    # Groups are read from the DB on every request (not trusted from the token), so
    # revoking someone's access takes effect immediately.
    user = await session.get(User, payload["sub"])
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Unknown user")
    return Principal(id=user.id, email=user.email, name=user.name,
                     groups=sorted({*user.groups, "everyone"}), is_admin=user.is_admin)


async def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer),
    token: str | None = Query(default=None, description="for <img> tags / EventSource"),
    session: AsyncSession = Depends(get_session),
) -> Principal:
    raw = creds.credentials if creds else token
    if not raw:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing token")
    return await _principal_from_token(raw, session)


async def admin_user(user: Principal = Depends(current_user)) -> Principal:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin only")
    return user


class RateLimiter:
    """Per-user sliding-window limiter (in-process; swap for Redis when scaling out)."""

    def __init__(self) -> None:
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def __call__(self, user: Principal = Depends(current_user)) -> Principal:
        limit = get_settings().rate_limit_per_minute
        now = time.monotonic()
        q = self.hits[user.id]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                                f"Rate limit: {limit} requests/minute")
        q.append(now)
        return user


rate_limited = RateLimiter()
