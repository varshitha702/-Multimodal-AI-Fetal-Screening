"""Demo login for the pregnancy tool (Brief 4, M6c). **Not real authentication.**

`POST /api/v1/auth/demo-login` with a role (doctor / parent, and the patient id for a parent) returns a signed
token: base64url(JSON claims) + "." + HMAC-SHA256 of it with `CARMENTAAI_DEMO_TOKEN_SECRET`. There are no passwords
and no user accounts; anyone can log in as either role. The token only lets the API and the website show the right
view (a parent sees only their own pregnancy, in plain language). A real deployment needs an identity provider
(Phase-2, docs/ROADMAP.md). Academic research prototype, not a medical device.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import dataclass

from backend.app.core.errors import NotAuthenticatedError

ROLES = ("doctor", "parent")


@dataclass(frozen=True)
class DemoUser:
    role: str
    patient_id: int | None = None


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sign(body: str, secret: str) -> str:
    return _b64(hmac.new(secret.encode(), body.encode(), hashlib.sha256).digest())


def make_token(user: DemoUser, secret: str, hours: float, now: float | None = None) -> tuple[str, int]:
    exp = int((now if now is not None else time.time()) + hours * 3600)
    body = _b64(json.dumps({"role": user.role, "patient_id": user.patient_id, "exp": exp},
                           separators=(",", ":")).encode())
    return f"{body}.{_sign(body, secret)}", exp


def read_token(token: str, secret: str, now: float | None = None) -> DemoUser:
    try:
        body, sig = token.split(".")
        ok = hmac.compare_digest(sig, _sign(body, secret))
        claims = json.loads(_unb64(body)) if ok else None
    except (ValueError, json.JSONDecodeError) as exc:
        raise NotAuthenticatedError("Malformed token; log in again") from exc
    if not ok:
        raise NotAuthenticatedError("Invalid token signature; log in again")
    if claims.get("exp", 0) < (now if now is not None else time.time()):
        raise NotAuthenticatedError("Token expired; log in again")
    if claims.get("role") not in ROLES:
        raise NotAuthenticatedError("Unknown role in token")
    return DemoUser(claims["role"], claims.get("patient_id"))
