"""
General store of JSON files under a root directory. ServiceStore (and through it SessionStore
and CacheStore) inherit from it; other components (e.g. the API's AppStore) use it directly.

— Dict --serialize--> JSON --write--> <root>/<key>.json
— <root>/<key>.json --read--> JSON --deserialize--> Dict

Keys are relative POSIX paths without the extension, so callers choose their own structure:

    <root>/
        <key>.json              # e.g. <doc_hash>.json
        <dir>/<key>.json        # e.g. <app_id>/app.json

Write modes:
    "x": create only; writing an existing key raises FileExistsError and leaves the file as it was.
    "w": overwrite; the file is replaced atomically, so a reader sees the old or the new content.
"""

import json
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List

from ragsuite.utilities import err

logger: logging.Logger = logging.getLogger(__name__)

_MODES = ("x", "w")


class JSONDiskStore:
    def __init__(self, root_dir: str | Path, mode: str = "x"):
        """
        Creates nothing on disk: directories are made when the first file is written into them.

        Args:
            root_dir:
                directory every key is relative to.
            mode:
                default write mode of `dump` ("x" or "w", see the module docstring).
        """
        self._check_mode(mode)
        self.root = Path(root_dir)
        self.mode = mode

    @staticmethod
    def _check_mode(mode: str) -> None:
        if mode not in _MODES:
            err.log_and_raise(
                logger, ValueError(f"Unknown write mode `{mode}`. Available: {', '.join(_MODES)}")
            )

    def path(self, key: str) -> Path:
        """The file a key is stored in. Keys must stay inside the root (no absolute paths, no "..")."""
        parts = key.split("/")
        if PurePosixPath(key).is_absolute() or any(part in ("", ".", "..") for part in parts):
            err.log_and_raise(logger, ValueError(f"Invalid key `{key}`: must be a relative path inside the store"))
        return self.root.joinpath(*parts).with_name(f"{parts[-1]}.json")

    def dump(self, data: Dict[str, Any], key: str | None = None, mode: str | None = None) -> str:
        """
        Writes `data` to the key's file.

        Args:
            key:
                where to store the data. None generates a unique one from the current timestamp
                (down to the microsecond, so consecutive calls don't collide).
            mode:
                "x" or "w"; None uses the store's default mode.
        Returns:
            the key the data was stored under.
        """
        if mode is None:
            mode = self.mode
        self._check_mode(mode)
        if key is None:
            key = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        # Serialize fully in memory first: if the data contains a non-JSON-serializable object,
        # TypeError is raised here, before any file is created. Streaming with json.dump() would
        # leave a truncated, unreadable file behind (and mode "x" would then block any retry).
        payload = json.dumps(data, ensure_ascii=False, indent=4)
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        if mode == "x":
            with open(path, "x", encoding="utf-8") as handle:
                handle.write(payload)
        else:
            # Written to a uniquely named file next to the target and renamed over it: the rename
            # is atomic, and concurrent writers never share a temporary file.
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
            ) as handle:
                handle.write(payload)
            os.replace(handle.name, path)
        return key

    def load(self, key: str) -> Dict[str, Any]:
        """Raises FileNotFoundError for a missing key and json.JSONDecodeError for a corrupted file."""
        with open(self.path(key), "r", encoding="utf-8") as handle:
            return json.load(handle)

    def exists(self, key: str) -> bool:
        return self.path(key).is_file()

    def delete(self, key: str) -> None:
        """Removes the key's file; a missing key is not an error."""
        self.path(key).unlink(missing_ok=True)

    def keys(self, subdir: str = "") -> List[str]:
        """
        Keys of the files directly in `subdir` ("" = the root), relative to the root and sorted;
        an empty list if the directory doesn't exist.
        """
        directory = self.root.joinpath(*subdir.split("/")) if subdir else self.root
        if not directory.is_dir():
            return []
        prefix = f"{subdir}/" if subdir else ""
        return sorted(prefix + p.stem for p in directory.iterdir() if p.is_file() and p.suffix == ".json")
