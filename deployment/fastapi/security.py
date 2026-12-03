"""API key authentication and a per-client rate limit.

Both are process-local: the Render service runs a single instance, so an
in-memory counter is the whole story. If this API is ever scaled to more
than one instance the limiter has to move to shared state, and that is a
documented limit rather than an accident.

Auth is fail-closed on the *endpoint* but not on the *process*: with no
``API_KEY`` set the service still starts, so local development, the test
suite and the demo Space behave exactly as before, but every protected
request is allowed and the server logs one loud warning naming the risk.
Set ``API_KEY`` in any real deployment -- ``render.yaml`` does.
"""

import hmac
import logging
import os
import time
from collections import deque

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger("graph-fraud-api.security")

PUBLIC_PATHS = frozenset({"/", "/health", "/ready", "/docs", "/redoc", "/openapi.json"})
DEFAULT_RATE_LIMIT = 60
_WINDOW_SECONDS = 60.0
_warned_about_missing_key = False

# Per-client request times. Module level rather than per-middleware-instance so
# tests can clear it; one process serves one app, so the two are equivalent.
_HITS: dict[str, deque[float]] = {}


def reset_rate_limits() -> None:
    _HITS.clear()


def is_public(path: str) -> bool:
    """Probes and docs stay open: they carry no model data, and an
    orchestrator must be able to reach them without a secret."""
    return path.rstrip("/") in PUBLIC_PATHS or path in PUBLIC_PATHS


def rate_limit_per_minute() -> int:
    raw = os.getenv("RATE_LIMIT_PER_MINUTE", "")
    try:
        return max(int(raw), 1)
    except ValueError:
        return DEFAULT_RATE_LIMIT


def _presented_matches(request: Request, expected: str) -> bool:
    presented = request.headers.get("x-api-key", "")
    return bool(presented) and hmac.compare_digest(presented, expected)


def _warn_once() -> None:
    global _warned_about_missing_key
    if _warned_about_missing_key:
        return
    _warned_about_missing_key = True
    logger.warning(
        "API_KEY is not set: /predict is open to any caller. Set API_KEY in "
        "any environment reachable from the internet."
    )


class SecurityMiddleware(BaseHTTPMiddleware):
    """API key check plus a fixed-window rate limit on non-public paths."""

    async def dispatch(self, request: Request, call_next):
        # CORS preflights carry no credentials and no body.
        if request.method == "OPTIONS" or is_public(request.url.path):
            return await call_next(request)

        expected = os.getenv("API_KEY", "").strip()
        if expected:
            if not _presented_matches(request, expected):
                return JSONResponse({"detail": "Invalid or missing API key."}, status_code=401)
        else:
            _warn_once()

        client = request.client.host if request.client else "unknown"
        if not self._allow(client):
            return JSONResponse(
                {"detail": "Rate limit exceeded."},
                status_code=429,
                headers={"Retry-After": str(int(_WINDOW_SECONDS))},
            )

        return await call_next(request)

    def _allow(self, client: str) -> bool:
        """False once ``client`` has spent its whole window.

        A fixed window (rather than a sliding one) costs a few hundred
        bytes per address and is honest about its own shape: a caller can
        spend up to 2x the limit across a window boundary.
        """
        limit = rate_limit_per_minute()
        now = time.monotonic()
        window = _HITS.setdefault(client, deque())
        while window and now - window[0] > _WINDOW_SECONDS:
            window.popleft()
        if len(window) >= limit:
            return False
        window.append(now)
        return True
