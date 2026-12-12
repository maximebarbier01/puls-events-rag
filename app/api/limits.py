"""
Limites d'usage de la démo publique (v2, phase 4, besoin B7 « coût maîtrisé »).

Chaque question déclenche un appel payant à l'API Mistral : sans limite, n'importe qui pourrait
vider le budget. Deux garde-fous, en mémoire (un seul processus, pas de base de données) :
- par adresse IP, sur une heure glissante ;
- au total, par jour (UTC), tous visiteurs confondus.
Le plafond de dépense mensuel de la console Mistral reste le dernier filet.

RGPD : seules les adresses IP et l'heure des requêtes de la dernière heure sont gardées, en
mémoire, pour appliquer la limite ; les questions ne sont jamais conservées.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Callable

from fastapi import HTTPException, Request

from app.core.config import get_max_questions_per_day, get_max_questions_per_ip_per_hour

WINDOW_SECONDS = 3600


class UsageLimiter:
    def __init__(
        self,
        per_ip_per_hour: int,
        per_day: int,
        clock: Callable[[], float] = time.time,
    ):
        self.per_ip_per_hour = per_ip_per_hour
        self.per_day = per_day
        self.clock = clock
        self._lock = threading.Lock()
        self._by_ip: dict[str, deque[float]] = {}
        self._day: str | None = None
        self._day_count = 0

    def check(self, ip: str) -> None:
        """Compter une question ; lever une erreur 429 si une limite est atteinte."""
        now = self.clock()
        today = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        with self._lock:
            if today != self._day:
                self._day, self._day_count = today, 0
            if self.per_day and self._day_count >= self.per_day:
                raise HTTPException(
                    status_code=429,
                    detail="La démo a atteint son nombre de questions pour aujourd'hui. "
                    "Revenez demain !",
                )
            hits = self._by_ip.setdefault(ip, deque())
            while hits and hits[0] <= now - WINDOW_SECONDS:
                hits.popleft()
            if self.per_ip_per_hour and len(hits) >= self.per_ip_per_hour:
                raise HTTPException(
                    status_code=429,
                    detail="Trop de questions en une heure depuis cette connexion. "
                    "Réessayez un peu plus tard.",
                )
            hits.append(now)
            self._day_count += 1
            # Oubli des adresses sans requête dans la dernière heure.
            for key in [
                k for k, v in self._by_ip.items() if not v or v[-1] <= now - WINDOW_SECONDS
            ]:
                del self._by_ip[key]


def client_ip(request: Request) -> str:
    """Adresse du visiteur. Derrière le proxy de l'hébergeur, c'est la première adresse de
    X-Forwarded-For ; en local, l'adresse de la connexion."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "inconnue"


def build_limiter() -> UsageLimiter:
    return UsageLimiter(get_max_questions_per_ip_per_hour(), get_max_questions_per_day())


def enforce_usage_limits(request: Request) -> None:
    """Dépendance FastAPI de POST /ask."""
    limiter = getattr(request.app.state, "limiter", None)
    if limiter is not None:
        limiter.check(client_ip(request))
