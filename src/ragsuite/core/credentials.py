"""
Secrets (API keys, tokens) are read from the process environment by whoever uses them.

The library never loads a `.env` file: putting secrets into the environment is up to the
application (the entry points load `.env`) or the deployment (Docker, a secret manager).
"""

import logging
import os

from pydantic import SecretStr

from ragsuite.utilities import err

logger: logging.Logger = logging.getLogger(__name__)


def get_secret(name: str) -> SecretStr:
    """
    Returns the secret stored in the environment variable `name`.
    Raises if the secret isn't available, naming the variable to set.
    """
    # An empty value (e.g. `HF_TOKEN=` in a `.env` file) counts as missing.
    if not (value := os.getenv(name, "").strip()):
        err.log_and_raise(logger, ValueError(f"Environment variable `{name}` is not set."))
    return SecretStr(value)
