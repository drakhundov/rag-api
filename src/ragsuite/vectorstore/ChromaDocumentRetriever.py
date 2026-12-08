import logging
from typing import Dict, List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from ragsuite.core.config import load_conf
from ragsuite.core.ports import Splitter
from ragsuite.core.types import QueryStr
from ragsuite.embedding import DocumentEmbedder
from ragsuite.utilities import docutils


logger: logging.Logger = logging.getLogger(__name__)


# Interface: ports/Retriever
class ChromaDocumentRetriever:
    def __init__(
        self,
        docs: List[Document],
        text_splitter: Splitter,
        chroma_index_dir: str = None,
    ):
        logger.debug("Starting ChromaDocumentRetriever initialization")
        with load_conf() as conf:
            if chroma_index_dir is None:
                chroma_index_dir = str(conf.paths.chroma_index_dir)
        self.persist_dir = chroma_index_dir
        self.emb_model = DocumentEmbedder()
        self.text_splitter = text_splitter
        logger.debug("Loading index")
        # Opens the persisted index (or creates an empty one); documents are added separately,
        # so an empty `docs` list is fine.
        self.vs = Chroma(embedding_function=self.emb_model, persist_directory=self.persist_dir)
        if docs:
            self.add_docs(docs, do_split=True)
        logger.debug("ChromaDocumentRetriever initialized")

    def retrieve(self, query: QueryStr, top_k: int = 4) -> List[Document]:
        logger.debug(f"Retrieving {query}")
        return self.vs.as_retriever(search_kwargs={"k": top_k}).invoke(query)

    @staticmethod
    def _dedup_by_id(docs: List[Document]) -> Dict[str, Document]:
        """
        Gives each chunk an id derived from its content and metadata (source, page, chunk index).
        Chroma upserts by id, so re-indexing the same file replaces its chunks instead of
        duplicating them; identical chunks within one batch are kept once (Chroma rejects
        duplicate ids in a batch).
        """
        by_id: Dict[str, Document] = {}
        for doc in docs:
            by_id.setdefault(docutils.compute_doc_hash(doc), doc)
        return by_id

    def add_docs(self, docs: List[Document], do_split: bool = False):
        logger.debug(f"Adding {len(docs)} documents to the retriever")
        if do_split:
            docs = self.text_splitter.split(docs)
        by_id = self._dedup_by_id(docs)
        if not by_id:
            logger.debug("Nothing to index")
            return
        self.vs.add_documents(list(by_id.values()), ids=list(by_id.keys()))

    # ! Used to make sure compatibility with LangChain pipelines.
    def invoke(self, input, *args, **kwargs):
        return self.vs.as_retriever().invoke(input, *args, **kwargs)
