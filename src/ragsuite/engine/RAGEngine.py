import logging
from typing import List, Dict

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from ragsuite.core.config import load_conf
from ragsuite.core.ports import Retriever, LLMClient
from ragsuite.routing import HeuristicRouter
from ragsuite.core.types import Answer, RRFConfig, QueryStr, QueryList, TranslationContext
from ragsuite.utilities import cli, docutils

logger: logging.Logger = logging.getLogger(__name__)

#TODO possibly implement lemmatization


class RAGEngine:
    def __init__(
        self, doc_retriever: Retriever, chat_model: LLMClient, sys_prompt_template: PromptTemplate,
        rrf_conf: RRFConfig | None
    ):
        """
        Args:
            rrf_conf:
                reciprocal rank fusion settings. None uses RETRIEVAL.RRF_TOP_K and RETRIEVAL.RRF_K
                from the configuration.
        """
        self.doc_retriever = doc_retriever
        self.chat_model = chat_model
        self.sys_prompt_template = sys_prompt_template
        with load_conf() as conf:
            if rrf_conf is None:
                rrf_conf = RRFConfig(top_k=conf.retrieval.rrf_top_k, k_rrf=conf.retrieval.rrf_k)
            self.top_k = conf.retrieval.top_k
            self.quantity = conf.router.quantity
            self.hyde_max_tokens = conf.router.hyde_max_tokens
        self.rrf_conf = rrf_conf

    def answer(self, query: QueryStr, top_k: int | None = None) -> Answer:
        """
        Translates the query, retrieves for every translation, fuses the rankings and has the
        model answer from the fused chunks, which are returned with the answer as its sources.

        Args:
            top_k:
                documents retrieved per (translated) query. None uses RETRIEVAL.TOP_K.
        """
        if top_k is None:
            top_k = self.top_k
        logger.debug(f"Generating answer for query: {query}")
        router = HeuristicRouter(
            config=TranslationContext(
                query=query, quantity=self.quantity, max_tokens=self.hyde_max_tokens
            ),
            chat_model=self.chat_model
        )
        router.build_route()
        qlist: QueryList = router.run_route()
        docs: List[List[Document]] = []
        for q in qlist:
            docs.append(self.doc_retriever.retrieve(q, top_k=top_k))
        # Weed out the most relevant documents using Reciprocal Rank Fusion.
        ranked_docs: List[Document] = self.perform_rrf(docs)
        text = self.chat_model.generate(self.sys_prompt_template, query, ranked_docs)
        return Answer(text=text, sources=ranked_docs)

    @staticmethod
    def _doc_key(doc: Document) -> str:
        """Identifies a document across rankings: its vector-store id, else a hash of its content."""
        return doc.id or doc.metadata.get("id") or doc.metadata.get("chunk_id") or docutils.compute_doc_hash(doc)

    @cli.with_temp_message(message="Performing reciprocal rank fusion...")
    def perform_rrf(self, docs: List[List[Document]]) -> List[Document]:
        top_k = self.rrf_conf.top_k
        k_rrf = self.rrf_conf.k_rrf
        logger.debug("Performing reciprocal rank fusion")
        scores: Dict[str, float] = {}
        first_seen: Dict[str, Document] = {}
        for ranking in docs:
            for r, doc in enumerate(ranking, start=1):
                doc_id = self._doc_key(doc)
                if doc_id not in first_seen:
                    first_seen[doc_id] = doc
                scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k_rrf + r)
        # sorted() is stable: equal scores keep first-seen order.
        fused = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [first_seen[doc_id] for doc_id, _ in fused][:top_k]
