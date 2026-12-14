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
from langchain_openai import OpenAIEmbeddings
from pydantic import SecretStr

from ragsuite.core.config import load_conf
from ragsuite.core.credentials import get_secret
from ragsuite.store import CacheStore
from ragsuite.utilities import err, hashing

logger: logging.Logger = logging.getLogger(__name__)

# Builds an embedding backend from the model name, the provider's base URL and its API key.
EmbedderFactory = Callable[[str, str, SecretStr], Embeddings]


def _huggingface(model_name: str, base_url: str, api_key: SecretStr) -> Embeddings:
    # Hugging Face serves embeddings through its own feature-extraction API, not the
    # OpenAI-compatible router at `base_url` (that one only serves chat models).
    return HuggingFaceEndpointEmbeddings(
        model=model_name, huggingfacehub_api_token=api_key.get_secret_value()
    )


def _openai_compatible(model_name: str, base_url: str, api_key: SecretStr) -> Embeddings:
    return OpenAIEmbeddings(
        model=model_name,
        base_url=base_url,
        api_key=api_key,
        # By default the texts are tokenized with OpenAI's tokenizer and sent as token ids,
        # which only OpenAI's own models understand: send the texts themselves.
        check_embedding_ctx_length=False,
        # The OpenAI SDK asks for base64-encoded vectors unless told otherwise; plain floats
        # are what every OpenAI-compatible server returns.
        model_kwargs={"encoding_format": "float"},
    )


class DocumentEmbedder(Embeddings):
    """
    Process-wide singleton: `DocumentEmbedder()` always returns the same instance, which is
    built on first use from the provider configured under "EMBEDDER" in `config.json`.
    Document embeddings are cached on disk, keyed by provider, model and text.
    """

    # Keyed by the provider names under "PROVIDERS" in `config.json`.
    _providers: Dict[str, EmbedderFactory] = {
        "huggingface": _huggingface,
        "openrouter": _openai_compatible,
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
            self.batch_size = conf.embedder.batch_size
        if (factory := self._providers.get(provider.name)) is None:
            err.log_and_raise(
                logger,
                ValueError(
                    f"No embedder for provider `{provider.name}`. Available: {', '.join(self._providers)}"
                ),
            )
        self.provider = provider.name
        self.model_name = model_name
        self._backend = factory(model_name, provider.base_url, get_secret(provider.api_key_env))
        self._cache = CacheStore(svc_id="embeddings")
        logger.debug("DocumentEmbedder initialized (provider=%s, model=%s)", provider.name, model_name)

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
        # Sent in batches of EMBEDDER.BATCH_SIZE: bounded requests, and each batch is cached as soon
        # as it arrives, so a failure part-way keeps what was already embedded.
        pending = list(missing.items())
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start:start + self.batch_size]
            new_embs = self._backend.embed_documents([texts[indices[0]] for _, indices in batch])
            for (cache_key, indices), emb in zip(batch, new_embs):
                for i in indices:
                    embs[i] = emb
                self._cache.set(cache_key=cache_key, data={"embedding": emb})
        return embs

    def embed_query(self, text: str) -> List[float]:
        # Queries are rarely repeated, so they skip the cache.
        return self._backend.embed_query(text)
