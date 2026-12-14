import logging
import os
from datetime import datetime
from typing import List

from langchain_core.documents import Document
from langchain_core.language_models.base import LanguageModelInput
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from ragsuite.core.config import load_conf
from ragsuite.core.credentials import get_secret
from ragsuite.store import SessionStore
from ragsuite.core.types import QueryStr, ResponseStr
from ragsuite.utilities import err

logger: logging.Logger = logging.getLogger(__name__)


# Interface: ports/LLMClient
class OpenAIClient(Runnable):
    """Client for OpenAI-compatible models, served by the provider set in LLM.PROVIDER."""
    def __init__(self, model_name: str | None = None, api_key: SecretStr | None = None):
        """
        Args:
            model_name:
                full model name (e.g. "openai/gpt-oss-120b"). None uses the one from the configuration.
            api_key:
                None reads the key from the environment variable the provider names in API_KEY_ENV.
        """
        logger.debug("Starting OpenAIClient initialization")
        with load_conf() as conf:
            provider = conf.llm.provider
            if model_name is None:
                model_name = conf.llm.model_name
        if api_key is None:
            api_key = get_secret(provider.api_key_env)
        self._llm_model = ChatOpenAI(
            model=model_name, base_url=provider.base_url, api_key=api_key
        )
        self.session_store = SessionStore(svc_id="openai-client")
        logger.debug("OpenAIClient initialized (provider=%s, model=%s)", provider.name, model_name)

    @staticmethod
    def format_context(context_docs: List[Document]) -> str:
        """
        Renders the retrieved documents as plain text for the prompt, each headed by its
        source file and page, so the model can cite them (e.g. "p.3").
        """
        blocks: List[str] = []
        for i, doc in enumerate(context_docs, start=1):
            meta = doc.metadata or {}
            header = f"[{i}]"
            if source := meta.get("source"):
                header += f" {os.path.basename(str(source))}"
            # The PDF loader stores the printed page label and a 0-based page index.
            if (page := meta.get("page_label")) is not None:
                header += f", p.{page}"
            elif isinstance(meta.get("page"), int):
                header += f", p.{meta['page'] + 1}"
            blocks.append(f"{header}\n{doc.page_content.strip()}")
        return "\n\n".join(blocks)

    def generate(
        self, prompt_templ: PromptTemplate, query: QueryStr, context_docs: List[Document]
    ) -> ResponseStr:
        logger.debug(f"Generating the answer for query: {query}")
        chain = prompt_templ | self._llm_model
        context = self.format_context(context_docs)
        response = chain.invoke({"query": query, "context": context}).content
        self.session_store.record(
            {"query": query, "context": context, "response": response},
            session_id=datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
        )
        if isinstance(response, str):
            return ResponseStr(response)
        elif isinstance(response, list):
            response_lst = []
            for item in response:
                if isinstance(item, str):
                    response_lst.append(ResponseStr(item))
                elif isinstance(item, dict):
                    response_lst.append(ResponseStr("\n".join([f"{k}: {v}" for k, v in item.items()])))
            return ResponseStr("\n".join(response_lst))
        err.log_and_raise(logger, TypeError(f"Unexpected response type: {type(response)}"))

    # ! Used to ensure compatibility with LangChain pipelines.
    def invoke(self, _input: LanguageModelInput, *args, **kwargs):
        return self._llm_model.invoke(_input, *args, **kwargs)
