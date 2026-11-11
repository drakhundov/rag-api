"""This module deals with configuration (paths, embedder, prompt templates). Secrets live in `credentials.py`."""

import json
import logging
import logging.handlers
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


@dataclass(frozen=True)
class _LLMConfig:
    model_name: str
    # Endpoint of an OpenAI-compatible API (HF router, OpenRouter, a local server, ...).
    base_url: str


@dataclass(frozen=True)
class _EmbedderConfig:
    provider: str
    model_name: str


@dataclass(frozen=True)
class _Config:
    paths: _Paths
    llm: _LLMConfig
    embedder: _EmbedderConfig
    prompt_templ_lst: _PromptTemplateList

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def _configure_logging(logs_dir: Path) -> None:
    """
    Attach a rotating file handler to the `ragsuite` logger namespace so every
    `logging.getLogger(__name__)` call in the package (all named `ragsuite.*`)
    propagates up and actually gets written somewhere.
    """
    logs_dir.mkdir(parents=True, exist_ok=True)
    ragsuite_logger = logging.getLogger("ragsuite")
    if ragsuite_logger.handlers:
        # Already configured (e.g. `load_conf` was reloaded after a cache clear).
        return
    ragsuite_logger.setLevel(logging.DEBUG)
    handler = logging.handlers.RotatingFileHandler(
        logs_dir / "ragsuite.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    ragsuite_logger.addHandler(handler)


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
        print(f"Project directory: {proj_dir}")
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
    )
    llm = _LLMConfig(
        model_name=resolved["LLM"]["MODEL_NAME"],
        base_url=resolved["LLM"]["BASE_URL"],
    )
    embedder = _EmbedderConfig(
        provider=resolved["EMBEDDER"]["PROVIDER"],
        model_name=resolved["EMBEDDER"]["MODEL_NAME"],
    )
    _configure_logging(paths.logs_dir)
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
        prompt_templ_lst=prompt_templ_lst
    )


__all__ = ["load_conf"]
