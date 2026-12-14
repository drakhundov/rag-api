"""
Per-app API tokens: JWTs signed with the server's secret (HS256), carrying the app id, the app's
token version and an expiry. Checking the signature and expiry needs no state; checking the
version against the app's record is what makes per-app revocation possible (see `AppStore`).
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import jwt
from pydantic import SecretStr

from ragsuite.utilities import err

logger: logging.Logger = logging.getLogger(__name__)

_ALGORITHM = "HS256"


@dataclass(frozen=True)
class TokenClaims:
    app_id: str
    token_version: int


def issue_token(app_id: str, token_version: int, secret: SecretStr, ttl_seconds: int) -> tuple[str, datetime]:
    """Returns the signed token and when it expires."""
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(seconds=ttl_seconds)
    claims = {"sub": app_id, "ver": token_version, "iat": now, "exp": expires_at}
    return jwt.encode(claims, secret.get_secret_value(), algorithm=_ALGORITHM), expires_at


def read_token(token: str, secret: SecretStr) -> TokenClaims:
    """
    Verifies the signature and expiry and returns the claims.
    Raises jwt.InvalidTokenError (or a subclass, e.g. ExpiredSignatureError) otherwise.
    """
    claims = jwt.decode(
        token,
        secret.get_secret_value(),
        algorithms=[_ALGORITHM],
        options={"require": ["sub", "ver", "exp"]},
    )
    if not isinstance(claims["ver"], int):
        err.log_and_raise(logger, jwt.InvalidTokenError("Token version must be an integer"))
    return TokenClaims(app_id=claims["sub"], token_version=claims["ver"])
