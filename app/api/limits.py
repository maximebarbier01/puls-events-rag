"""
Limites d'usage côté API FastAPI : traduit UsageLimitExceeded (app/core/limits.py) en
réponse HTTP 429 sur POST /ask.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from app.core.limits import UsageLimiter, UsageLimitExceeded, build_limiter

__all__ = ["UsageLimiter", "build_limiter", "client_ip", "enforce_usage_limits"]


def client_ip(request: Request) -> str:
    """Adresse du visiteur. Derrière le proxy de l'hébergeur, c'est la première adresse de
    X-Forwarded-For ; en local, l'adresse de la connexion."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "inconnue"


def enforce_usage_limits(request: Request) -> None:
    """Dépendance FastAPI de POST /ask."""
    limiter = getattr(request.app.state, "limiter", None)
    if limiter is None:
        return
    try:
        limiter.check(client_ip(request))
    except UsageLimitExceeded as error:
        raise HTTPException(status_code=429, detail=str(error)) from error
