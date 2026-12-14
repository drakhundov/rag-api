"""This module deals with configuration (paths, LLM, embedder, pipeline parameters, prompt templates). Secrets live in `credentials.py`."""

import json
import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List

from ragsuite.utilities import err, string

logger: logging.Logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class _PromptTemplateConfig:
    input_variables: List[str]
    template: str


@dataclass(frozen=True)
class _PromptTemplateList:
    system: _PromptTemplateConfig
    multi_query_rag_prompt: _PromptTemplateConfig
    hyde_rag_prompt: _PromptTemplateConfig
    decomposition_rag_prompt: _PromptTemplateConfig
    step_back_rag_prompt: _PromptTemplateConfig


@dataclass(frozen=True)
class _Paths:
    proj_dir: Path
    cache_dir: Path
    chroma_index_dir: Path
    logs_dir: Path
    sessions_dir: Path
    # One directory per API app: its record (app.json) and its vector index.
    apps_dir: Path
    # Runtime files of background processes (e.g. the API server's PID file).
    run_dir: Path


@dataclass(frozen=True)
class _ProviderConfig:
    """A model provider defined under "PROVIDERS" in `config.json`."""
    name: str
    # Endpoint of its OpenAI-compatible API (HF router, OpenRouter, a local server, ...).
    base_url: str
    # Environment variable that holds its API key; the key itself never goes in `config.json`.
    api_key_env: str


@dataclass(frozen=True)
class _LLMConfig:
    provider: _ProviderConfig
    model_name: str


@dataclass(frozen=True)
class _EmbedderConfig:
    provider: _ProviderConfig
    model_name: str
    # Most texts sent to the embedding backend in one request.
    batch_size: int


@dataclass(frozen=True)
class _CacheConfig:
    ttl_seconds: int


@dataclass(frozen=True)
class _SplitterConfig:
    # How many neighbouring sentences (on each side) form a sentence's context window.
    buffer_size: int
    # Percentile (0-100) of adjacent-window distances above which the text is split.
    breakpoint_percentile: float


@dataclass(frozen=True)
class _RouterConfig:
    # Queries with at most this many words count as short (no multi-query).
    short_query_max_words: int
    # How many queries a translator generates (multi-query, decomposition, step-back).
    quantity: int
    # Length limit of the hypothetical passage HyDE generates.
    hyde_max_tokens: int


@dataclass(frozen=True)
class _RetrievalConfig:
    # Documents retrieved per query.
    top_k: int
    # Documents kept after reciprocal rank fusion, and its k constant.
    rrf_top_k: int
    rrf_k: int


@dataclass(frozen=True)
class _ServerConfig:
    host: str
    port: int
    # How long an app's token stays valid after it is issued.
    token_ttl_seconds: int
    # How long `rag-server start`/`stop` wait for the background server to come up or shut down.
    wait_timeout_seconds: int


@dataclass(frozen=True)
class _Config:
    paths: _Paths
    llm: _LLMConfig
    embedder: _EmbedderConfig
    cache: _CacheConfig
    splitter: _SplitterConfig
    router: _RouterConfig
    retrieval: _RetrievalConfig
    server: _ServerConfig
    prompt_templ_lst: _PromptTemplateList

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def _provider(settings: dict, section: str) -> _ProviderConfig:
    """Resolves `settings[section]["PROVIDER"]` to its entry under "PROVIDERS"."""
    name = settings[section]["PROVIDER"]
    providers = settings["PROVIDERS"]
    if name not in providers:
        err.log_and_raise(
            logger,
            ValueError(
                f"{section}.PROVIDER `{name}` is not defined under PROVIDERS "
                f"(defined: {', '.join(providers)})."
            ),
        )
    return _ProviderConfig(
        name=name,
        base_url=providers[name]["BASE_URL"],
        api_key_env=providers[name]["API_KEY_ENV"],
    )


# `lru_cache` caches function output values, so that
# next time the function is called with the same
# arguments, the value is returned from cache.
# `maxsize=1` tells to only store one args-return_val pair.
@lru_cache(maxsize=1)
def load_conf() -> _Config:
    # The env variable is set in the testing environment.
    if (proj_dir_path := os.getenv("PROJ_DIR")) is not None:
        proj_dir = Path(proj_dir_path).resolve()
    else:
        # This file's path: PROJ_DIR/src/ragsuite/core/config.py
        # Thus, we need the 4th parent (0-indexed, so parents[3]).
        proj_dir = Path(__file__).resolve().parents[3]
    if not os.path.exists(proj_dir / "config.json"):
        err.log_and_raise(
            logger, FileNotFoundError(f"File `{proj_dir / 'config.json'}` does not exist.")
        )
    with open(proj_dir / "config.json") as fp:
        settings = {**json.load(fp), **{"PROJ_DIR": proj_dir}}
    resolved = dict(settings)
    for k, v in resolved.items():
        if isinstance(v, str):
            resolved[k] = string.replace_placeholders(v, resolved)
    paths = _Paths(
        proj_dir=proj_dir,
        cache_dir=Path(resolved["CACHE_DIR"]).resolve(),
        chroma_index_dir=Path(resolved["CHROMA_INDEX_DIR"]).resolve(),
        logs_dir=Path(resolved["LOGS_DIR"]).resolve(),
        sessions_dir=Path(resolved["SESSIONS_DIR"]).resolve(),
        apps_dir=Path(resolved["APPS_DIR"]).resolve(),
        run_dir=Path(resolved["RUN_DIR"]).resolve(),
    )
    llm = _LLMConfig(
        provider=_provider(resolved, "LLM"),
        model_name=resolved["LLM"]["MODEL_NAME"],
    )
    embedder = _EmbedderConfig(
        provider=_provider(resolved, "EMBEDDER"),
        model_name=resolved["EMBEDDER"]["MODEL_NAME"],
        batch_size=resolved["EMBEDDER"]["BATCH_SIZE"],
    )
    cache = _CacheConfig(ttl_seconds=resolved["CACHE"]["TTL_SECONDS"])
    splitter = _SplitterConfig(
        buffer_size=resolved["SPLITTER"]["BUFFER_SIZE"],
        breakpoint_percentile=resolved["SPLITTER"]["BREAKPOINT_PERCENTILE"],
    )
    router = _RouterConfig(
        short_query_max_words=resolved["ROUTER"]["SHORT_QUERY_MAX_WORDS"],
        quantity=resolved["ROUTER"]["QUANTITY"],
        hyde_max_tokens=resolved["ROUTER"]["HYDE_MAX_TOKENS"],
    )
    retrieval = _RetrievalConfig(
        top_k=resolved["RETRIEVAL"]["TOP_K"],
        rrf_top_k=resolved["RETRIEVAL"]["RRF_TOP_K"],
        rrf_k=resolved["RETRIEVAL"]["RRF_K"],
    )
    server = _ServerConfig(
        host=resolved["SERVER"]["HOST"],
        port=resolved["SERVER"]["PORT"],
        token_ttl_seconds=resolved["SERVER"]["TOKEN_TTL_SECONDS"],
        wait_timeout_seconds=resolved["SERVER"]["WAIT_TIMEOUT_SECONDS"],
    )
    logger.debug("Configuration loaded (project directory: %s)", proj_dir)
    prompt_templ_lst = _PromptTemplateList(
        system=_PromptTemplateConfig(
            input_variables=resolved["PROMPT_TEMPLATES"]["SYSTEM"]["INPUT_VARIABLES"],
            template=resolved["PROMPT_TEMPLATES"]["SYSTEM"]["TEMPLATE"],
        ),
        multi_query_rag_prompt=_PromptTemplateConfig(
            input_variables=resolved["PROMPT_TEMPLATES"]["MULTI_QUERY_RAG_PROMPT"][
                "INPUT_VARIABLES"
            ],
            template=resolved["PROMPT_TEMPLATES"]["MULTI_QUERY_RAG_PROMPT"]["TEMPLATE"],
        ),
        hyde_rag_prompt=_PromptTemplateConfig(
            input_variables=resolved["PROMPT_TEMPLATES"]["HYDE_RAG_PROMPT"][
                "INPUT_VARIABLES"
            ],
            template=resolved["PROMPT_TEMPLATES"]["HYDE_RAG_PROMPT"]["TEMPLATE"],
        ),
        decomposition_rag_prompt=_PromptTemplateConfig(
            input_variables=resolved["PROMPT_TEMPLATES"]["DECOMPOSITION_RAG_PROMPT"][
                "INPUT_VARIABLES"
            ],
            template=resolved["PROMPT_TEMPLATES"]["DECOMPOSITION_RAG_PROMPT"][
                "TEMPLATE"
            ],
        ),
        step_back_rag_prompt=_PromptTemplateConfig(
            input_variables=resolved["PROMPT_TEMPLATES"]["STEP_BACK_RAG_PROMPT"][
                "INPUT_VARIABLES"
            ],
            template=resolved["PROMPT_TEMPLATES"]["STEP_BACK_RAG_PROMPT"]["TEMPLATE"],
        ),
    )
    return _Config(
        paths=paths,
        llm=llm,
        embedder=embedder,
        cache=cache,
        splitter=splitter,
        router=router,
        retrieval=retrieval,
        server=server,
        prompt_templ_lst=prompt_templ_lst
    )


__all__ = ["load_conf"]
