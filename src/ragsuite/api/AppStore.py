"""
API apps on disk. Each app owns a directory:

    <APPS_DIR>/<app_id>/
        app.json    # {"app_id", "name", "token_version", "created_at"}
        index/      # the app's vector index

The token version is the only state behind the per-app tokens: a token is valid only while it
carries the app's current version, so raising the version revokes every older token of that app.
"""

import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from ragsuite.store import JSONDiskStore

logger: logging.Logger = logging.getLogger(__name__)

# App ids are uuid4 hex strings; anything else (e.g. "../x") never reaches the file system.
_APP_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True)
class AppRecord:
    app_id: str
    name: str
    token_version: int
    created_at: str


class AppStore:
    def __init__(self, apps_dir: str | Path):
        self._records = JSONDiskStore(apps_dir)
        # Serializes read-modify-write of app records (token rotation) within the process.
        self._lock = threading.Lock()

    @staticmethod
    def _key(app_id: str) -> str:
        return f"{app_id}/app"

    def index_dir(self, app_id: str) -> Path:
        return self._records.root / app_id / "index"

    def create(self, name: str) -> AppRecord:
        app = AppRecord(
            app_id=uuid.uuid4().hex,
            name=name,
            token_version=1,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        # "x": a new app never replaces an existing record.
        self._records.dump(asdict(app), self._key(app.app_id), mode="x")
        logger.info("Created app %s (%s)", app.app_id, name)
        return app

    def get(self, app_id: str) -> AppRecord | None:
        if not _APP_ID.fullmatch(app_id) or not self._records.exists(self._key(app_id)):
            return None
        return AppRecord(**self._records.load(self._key(app_id)))

    def rotate_token(self, app_id: str) -> AppRecord | None:
        """Raises the app's token version, which revokes all of its earlier tokens."""
        with self._lock:
            app = self.get(app_id)
            if app is None:
                return None
            app = replace(app, token_version=app.token_version + 1)
            # "w": replaced atomically, so a token check never reads half a record.
            self._records.dump(asdict(app), self._key(app_id), mode="w")
        logger.info("Rotated the token of app %s (version %d)", app_id, app.token_version)
        return app
