"""
The one embedder shared by the whole process.

The splitter, the vector store and query-time retrieval must all embed with the same
model, otherwise similarity scores between their vectors are meaningless. Making the
embedder a singleton rules that mismatch out within a process. Besides, it ensures
encapsulation as embedding logic could be modified easily without affecting the process.
"""

import logging
import threading
from typing import Callable, Dict, List

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEndpointEmbeddings

from ragsuite.core.config import load_conf
from ragsuite.core.credentials import get_secret
from ragsuite.store import CacheStore
from ragsuite.utilities import err, hashing

logger: logging.Logger = logging.getLogger(__name__)

# Builds an embedding backend for the given model name.
EmbedderFactory = Callable[[str], Embeddings]


def _huggingface_endpoint(model_name: str) -> Embeddings:
    return HuggingFaceEndpointEmbeddings(
        model=model_name, huggingfacehub_api_token=get_secret("HF_TOKEN").get_secret_value()
    )


class DocumentEmbedder(Embeddings):
    """
    Process-wide singleton: `DocumentEmbedder()` always returns the same instance, which is
    built on first use from the provider configured under "EMBEDDER" in `config.json`.
    Document embeddings are cached on disk, keyed by provider, model and text.
    """

    _providers: Dict[str, EmbedderFactory] = {
        "huggingface-endpoint": _huggingface_endpoint,
    }
    _instance: "DocumentEmbedder | None" = None
    # Chainlit indexes uploads in worker threads, so creation must not race.
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    # Initialized here rather than in __init__, which Python would re-run
                    # on the shared instance at every `DocumentEmbedder()` call.
                    instance._initialize()
                    cls._instance = instance
        return cls._instance

    def _initialize(self):
        logger.debug("Starting DocumentEmbedder initialization")
        with load_conf() as conf:
            provider = conf.embedder.provider
            model_name = conf.embedder.model_name
        if (factory := self._providers.get(provider)) is None:
            err.log_and_raise(
                logger,
                ValueError(
                    f"Unknown embedding provider `{provider}`. Available: {', '.join(self._providers)}"
                ),
            )
        self.provider = provider
        self.model_name = model_name
        self._backend = factory(model_name)
        self._cache = CacheStore(svc_id="embeddings")
        logger.debug("DocumentEmbedder initialized (provider=%s, model=%s)", provider, model_name)

    @classmethod
    def register_provider(cls, name: str, factory: EmbedderFactory) -> None:
        """Makes a backend selectable through EMBEDDER.PROVIDER in `config.json` (e.g. a fake one in tests)."""
        cls._providers[name] = factory

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embs: List[List[float] | None] = [None] * len(texts)
        cache_keys = [hashing.compute_hash([self.provider, self.model_name, text]) for text in texts]
        for i, cache_key in enumerate(cache_keys):
            hit, cached = self._cache.get(cache_key=cache_key)
            if hit and cached is not None:
                embs[i] = cached["embedding"]
        # Only send the texts that weren't cached to the backend, each distinct text once:
        # repeated texts (e.g. a PDF's page headers) share one embedding and one cache entry.
        missing: Dict[str, List[int]] = {}
        for i, emb in enumerate(embs):
            if emb is None:
                missing.setdefault(cache_keys[i], []).append(i)
        if missing:
            first_indices = [indices[0] for indices in missing.values()]
            new_embs = self._backend.embed_documents([texts[i] for i in first_indices])
            for (cache_key, indices), emb in zip(missing.items(), new_embs):
                for i in indices:
                    embs[i] = emb
                self._cache.set(cache_key=cache_key, data={"embedding": emb})
        return embs

    def embed_query(self, text: str) -> List[float]:
        # Queries are rarely repeated, so they skip the cache.
        return self._backend.embed_query(text)
