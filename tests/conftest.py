"""
Every test runs against a throwaway project directory: a copy of the repository's
`config.json` in a temporary PROJ_DIR, so cache, sessions, logs and the Chroma index are
written there and never into the repository. The embedder is a deterministic fake, so no
test needs network access or real credentials.
"""

import json
import string as _string
from pathlib import Path
from typing import List

import pytest
from langchain_core.embeddings import Embeddings

from ragsuite.core.config import load_conf
from ragsuite.embedding import DocumentEmbedder

REPO_DIR = Path(__file__).resolve().parents[1]
FAKE_EMBEDDER = "fake"


class FakeEmbeddings(Embeddings):
    """Letter-frequency vectors: texts about different things get different directions."""

    calls: List[List[str]] = []

    @staticmethod
    def _vector(text: str) -> List[float]:
        text = text.lower()
        # +1 keeps the vector non-zero for texts without letters.
        return [text.count(c) + 1.0 for c in _string.ascii_lowercase]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        FakeEmbeddings.calls.append(list(texts))
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vector(text)


def write_config(proj_dir: Path, **overrides) -> None:
    """Copies the repository's config.json into `proj_dir`, applying {"SECTION": {...}} overrides."""
    conf = json.loads((REPO_DIR / "config.json").read_text())
    conf["PROVIDERS"][FAKE_EMBEDDER] = {"BASE_URL": "http://fake.invalid/v1", "API_KEY_ENV": "FAKE_API_KEY"}
    conf["EMBEDDER"]["PROVIDER"] = FAKE_EMBEDDER
    for section, values in overrides.items():
        conf[section] = {**conf[section], **values} if isinstance(values, dict) else values
    (proj_dir / "config.json").write_text(json.dumps(conf))


def reset_singletons() -> None:
    load_conf.cache_clear()
    DocumentEmbedder._instance = None


@pytest.fixture(autouse=True)
def proj_dir(tmp_path, monkeypatch) -> Path:
    write_config(tmp_path)
    monkeypatch.setenv("PROJ_DIR", str(tmp_path))
    # Every provider gets a dummy key, so building a client never needs a real one.
    for provider in json.loads((tmp_path / "config.json").read_text())["PROVIDERS"].values():
        monkeypatch.setenv(provider["API_KEY_ENV"], "test-key")
    monkeypatch.setenv("ANONYMIZED_TELEMETRY", "False")  # Chroma
    DocumentEmbedder.register_provider(FAKE_EMBEDDER, lambda *_: FakeEmbeddings())
    FakeEmbeddings.calls = []
    reset_singletons()
    yield tmp_path
    reset_singletons()
