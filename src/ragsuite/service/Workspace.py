"""
A workspace is one collection of documents with its own vector index, plus the RAG engine
that answers from it. Every front-end works through workspaces: terminal mode in one over the
configured index directory, each Chainlit chat in a throwaway one, each API app in its own.
"""

import logging
from pathlib import Path
from typing import List, Mapping, Sequence

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from ragsuite.core.config import load_conf
from ragsuite.core.types import Answer, QueryStr
from ragsuite.engine import RAGEngine
from ragsuite.ingestion import FileSystemReader, SemanticTextSplitter
from ragsuite.llm import OpenAIClient
from ragsuite.vectorstore import ChromaDocumentRetriever

logger: logging.Logger = logging.getLogger(__name__)


class Workspace:
    def __init__(self, index_dir: str | Path | None = None):
        """
        Opens (or creates) the workspace's index and builds its engine.

        Args:
            index_dir:
                where the vector index is kept. None uses CHROMA_INDEX_DIR from the configuration.
        """
        logger.debug("Opening workspace (index: %s)", index_dir)
        doc_retriever = ChromaDocumentRetriever(
            docs=[],
            text_splitter=SemanticTextSplitter(),
            chroma_index_dir=None if index_dir is None else str(index_dir),
        )
        with load_conf() as conf:
            sys_prompt_template = PromptTemplate(
                input_variables=conf.prompt_templ_lst.system.input_variables,
                template=conf.prompt_templ_lst.system.template,
            )
        self.engine = RAGEngine(
            doc_retriever=doc_retriever,
            chat_model=OpenAIClient(),
            sys_prompt_template=sys_prompt_template,
            rrf_conf=None,  # Use RETRIEVAL from the configuration.
        )

    def add_files(self, files: Mapping[str, str] | Sequence[str]) -> List[str]:
        """
        Loads the files and indexes them.

        Args:
            files:
                {stored path: name to cite}. Uploads are stored under random names, so the answer
                should cite the name the user uploaded. A plain list of paths cites the paths.
        Returns:
            the cited names, in order.
        """
        names = dict(files) if isinstance(files, Mapping) else {str(p): str(p) for p in files}
        docs = FileSystemReader().load(list(names))
        for doc in docs:
            source = doc.metadata.get("source")
            doc.metadata["source"] = names.get(source, source)
        self.engine.doc_retriever.add_docs(docs, do_split=True)
        logger.debug("Indexed %d documents from %d files", len(docs), len(names))
        return list(names.values())

    def search(self, query: QueryStr, top_k: int | None = None) -> List[Document]:
        """
        Plain semantic search over the workspace's chunks (no query translation, no model call).

        Args:
            top_k:
                how many chunks to return. None uses RETRIEVAL.TOP_K.
        """
        if top_k is None:
            top_k = self.engine.top_k
        return self.engine.doc_retriever.retrieve(query, top_k=top_k)

    def ask(self, query: QueryStr) -> Answer:
        """Answers from the workspace's documents, with the chunks the answer was based on."""
        return self.engine.answer(query)
